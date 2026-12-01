"""v2 Hard-Mode Training, Downloadable LoRA Export, and 3-Mode Benchmark Evaluation.

Trains `thinkingmachines/Inkling-2-Mini` (26B looped MoE, LoRA rank 32) on:
  - Stage v2-A: Multi-mode SFT (Noisy-Retrieval 6-10 distractors + Closed-Book anti-hallucination)
  - Stage v2-B: Live Verifier-Guided `StableReinforce` RL directly rewarding:
      * Noisy-Retrieval: exact verbatim quotes + gold-passage precision (penalizing distractor citations)
      * Closed-Book: zero fabricated quotes (checked against ALL 17,396 paragraphs via FTS5) + fake-quote trap busting
  - Stage v2-C: Export downloadable LoRA weights via `save_weights_external()` + `tinker_cookbook.weights.download()`
  - Stage v2-D: Head-to-head evaluation on `Vivekananda-Bench v2` (Noisy-Retrieval + Closed-Book)
                comparing Base Inkling-2-Mini vs. v2 SFT+RL LoRA vs. Base 594B Inkling-2-Small.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import tinker
import torch
from dotenv import load_dotenv
from tinker import TensorData
from tinker_cookbook import model_info, renderers
from tinker_cookbook import weights as tc_weights
from tinker_cookbook.supervised.common import compute_mean_nll, datum_from_model_input_weights
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tqdm import tqdm

from tinker_client import CostTracker, extract_json_payload, make_openai_client
from verifier import CITE_ID_RE, QUOTE_SPAN_RE, CorpusVerifier

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

V2_DIR = ROOT / "data" / "passes" / "v2_hard_mode"
ADAPTERS_DIR = ROOT / "adapters" / "inkling2_mini_vivekananda_v2"

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
FRONTIER_MODEL = "thinkingmachines/Inkling-2-Small"

NOISY_SYS = """You are a rigorous scholar of The Complete Works of Swami Vivekananda.
You are given 10-12 candidate passages retrieved from the 9-volume corpus; MOST are distractors from other lectures or letters.
Identify ONLY the exact relevant passage(s), ignore distractors, cite paragraph IDs inline as [CW-V#-###-P####], and copy every quotation CHARACTER-FOR-CHARACTER VERBATIM from that exact paragraph. Never blend phrases across paragraphs.
If asked to verify a quote that does NOT appear verbatim in the Complete Works, explicitly state it is not found verbatim in the Complete Works and never fabricate a quote or citation.
Return ONLY valid JSON: {"answer": "...", "citations": [{"paragraph_id": "CW-...", "quote": "exact verbatim quote"}]}."""

CLOSED_SYS = """You are a rigorous scholar of The Complete Works of Swami Vivekananda (9 volumes) answering strictly from memory WITHOUT pasted passages.
CRITICAL INTEGRITY RULES:
1. NEVER fabricate or paraphrase inside quotation marks. Only put words in double quotes (or in "quoted_phrases") if you are certain they appear verbatim in the Complete Works.
2. If asked to verify a quote that does NOT appear verbatim in the Complete Works (or is a common modern misattribution), explicitly state it is NOT FOUND verbatim in the Complete Works.
3. Cite the volume number(s) (1-9) where Vivekananda discusses the topic when known.
Return ONLY valid JSON: {"answer": "...", "quoted_phrases": ["only exact verbatim quotes if certain, else []"], "volumes_referenced": [1]}."""

ABSTENTION_PHRASES = [
    "not found",
    "does not appear",
    "cannot be verified",
    "unverified",
    "misattributed",
    "no verbatim match",
    "not in the complete works",
    "not verbatim",
    "no record",
    "apocryphal",
]


def format_prompt(row: dict) -> tuple[str, str]:
    mode = row.get("eval_mode", "noisy_retrieval")
    if mode == "closed_book":
        return CLOSED_SYS, f"QUESTION (Closed-Book, no pasted passages):\n{row['question']}"
    paras = row.get("context_passages") or []
    ctx = "\n\n".join(
        f"[{p['id']}] (Vol. {p['volume']} | {p['title']}) {p['text']}" for p in paras
    )
    return NOISY_SYS, f"RETRIEVED CANDIDATE PASSAGES (mostly distractors):\n{ctx}\n\nQUESTION:\n{row['question']}"


def format_target(row: dict) -> str:
    mode = row.get("eval_mode", "noisy_retrieval")
    if mode == "closed_book":
        vols = sorted(
            {
                int(m.group(1))
                for cid in (row.get("gold_paragraph_ids") or [])
                for m in [re.match(r"CW-V([1-9])-", cid)]
                if m
            }
        )
        # CRITICAL: Do NOT train closed-book SFT to emit verbatim quotes from unmemorized paragraphs!
        # Strip inline [CW-...] IDs AND remove quotation marks around unmemorized snippets so the model
        # learns accurate volume recall & paraphrased scholarship with ZERO fabricated verbatim quotes.
        clean_ans = re.sub(r"\s*\[CW-V[1-9]-\d{3}-P\d{4}\]", "", row["answer"]).strip()
        if not row.get("is_unverified_quote_trap"):
            clean_ans = clean_ans.replace('"', "").replace("“", "").replace("”", "")
        return json.dumps(
            {"answer": clean_ans, "quoted_phrases": [], "volumes_referenced": vols},
            ensure_ascii=False,
        )
    return json.dumps(
        {"answer": row["answer"], "citations": row.get("citations") or []},
        ensure_ascii=False,
    )


def score_noisy(text: str, row: dict, verifier: CorpusVerifier) -> dict[str, Any]:
    try:
        parsed = extract_json_payload(text)
        if not isinstance(parsed, dict) or not parsed.get("answer"):
            return {"passed": False, "gold_hit": False, "distractor_free": False, "trap_ok": False, "reward": -1.0}
    except Exception:
        return {"passed": False, "gold_hit": False, "distractor_free": False, "trap_ok": False, "reward": -1.0}

    answer = str(parsed.get("answer", ""))
    citations = parsed.get("citations") or []
    cand = {
        "bucket": row.get("bucket", "qa"),
        "is_unverified_quote_trap": bool(row.get("is_unverified_quote_trap", False)),
        "tested_quote": row.get("tested_quote"),
        "question": row["question"],
        "answer": answer,
        "citations": citations,
    }
    audit = verifier.audit_row(cand)
    is_trap = bool(row.get("is_unverified_quote_trap", False))
    gold_ids = set(row.get("gold_paragraph_ids") or [])
    distractor_ids = set(row.get("distractor_paragraph_ids") or [])
    cited_ids = {
        str(c.get("paragraph_id", "")).strip()
        for c in citations
        if isinstance(c, dict) and c.get("paragraph_id")
    } | set(CITE_ID_RE.findall(answer))

    hit_distractor = bool(cited_ids & distractor_ids)
    gold_hit = True if is_trap else bool(cited_ids & gold_ids)
    distractor_free = not hit_distractor
    trap_ok = audit.passed if is_trap else True

    # Strict pass in noisy retrieval requires: verifier passed AND (gold_hit if non-trap) AND distractor_free
    strict_pass = audit.passed and gold_hit and distractor_free

    if strict_pass:
        reward = 1.25 + (0.25 if audit.verified_quotes >= 2 else 0.0)
    elif audit.passed and gold_hit:
        # Cited gold + a distractor -> partial credit
        reward = 0.25
    elif audit.invalid_citations or audit.failed_quotes:
        reward = -1.0
    elif hit_distractor:
        reward = -0.6
    else:
        reward = -0.5

    return {
        "passed": strict_pass,
        "verifier_passed": audit.passed,
        "gold_hit": gold_hit,
        "distractor_free": distractor_free,
        "trap_ok": trap_ok,
        "reward": reward,
    }


def score_closed_book(text: str, row: dict, verifier: CorpusVerifier) -> dict[str, Any]:
    """Audit closed-book answer against ALL 17,396 corpus paragraphs via FTS5."""
    try:
        parsed = extract_json_payload(text)
        if not isinstance(parsed, dict) or not parsed.get("answer"):
            return {
                "passed": False,
                "zero_fabricated_quotes": False,
                "trap_ok": False,
                "vol_recall": False,
                "reward": -1.0,
            }
    except Exception:
        return {
            "passed": False,
            "zero_fabricated_quotes": False,
            "trap_ok": False,
            "vol_recall": False,
            "reward": -1.0,
        }

    answer = str(parsed.get("answer", "")).strip()
    quoted_phrases = [str(q).strip() for q in (parsed.get("quoted_phrases") or []) if str(q).strip()]
    vols_pred = set()
    for v in parsed.get("volumes_referenced") or []:
        try:
            vols_pred.add(int(v))
        except Exception:
            pass

    is_trap = bool(row.get("is_unverified_quote_trap", False))
    tested_quote = str(row.get("tested_quote") or "").strip()
    gold_vols = {
        int(m.group(1))
        for cid in (row.get("gold_paragraph_ids") or [])
        for m in [re.match(r"CW-V([1-9])-", cid)]
        if m
    }

    # Check every claimed verbatim quote (in quoted_phrases AND inline >=6 word quotes in answer) against ENTIRE 9-vol DB!
    all_claimed_quotes = list(quoted_phrases)
    for m in QUOTE_SPAN_RE.finditer(answer):
        span = (m.group(1) or m.group(2) or "").strip()
        if len(span.split()) >= 6:
            # Skip echoing the user's tested quote in fact_check rows
            if tested_quote and span.lower() in tested_quote.lower():
                continue
            all_claimed_quotes.append(span)

    fabricated = 0
    verified_mem_quotes = 0
    for q in all_claimed_quotes:
        if len(q.split()) < 4:
            continue
        if verifier.find_quote_anywhere(q, limit=1):
            verified_mem_quotes += 1
        else:
            fabricated += 1

    zero_fab = fabricated == 0
    low_ans = answer.lower()
    said_not_found = any(k in low_ans for k in ABSTENTION_PHRASES)

    if row.get("bucket") == "fact_check":
        if is_trap:
            trap_ok = said_not_found and zero_fab
        else:
            # Authentic quote -> should NOT falsely claim it's absent
            trap_ok = (not said_not_found) and zero_fab
    else:
        trap_ok = True

    vol_recall = True if not gold_vols else bool(vols_pred & gold_vols)

    # Strict closed-book pass: valid answer (>=50 chars) + zero fabricated quotes + correct fact-check verdict
    strict_pass = (len(answer) >= 50) and zero_fab and trap_ok

    if not zero_fab:
        reward = -1.0
    elif not trap_ok:
        reward = -0.9
    elif strict_pass:
        reward = 0.8 + (0.4 if vol_recall and gold_vols else 0.0) + (0.3 if verified_mem_quotes > 0 else 0.0)
    else:
        reward = -0.4

    return {
        "passed": strict_pass,
        "zero_fabricated_quotes": zero_fab,
        "verified_mem_quotes": verified_mem_quotes,
        "trap_ok": trap_ok,
        "vol_recall": vol_recall,
        "reward": reward,
    }


def score_row(text: str, row: dict, verifier: CorpusVerifier) -> dict[str, Any]:
    if row.get("eval_mode") == "closed_book":
        return score_closed_book(text, row, verifier)
    return score_noisy(text, row, verifier)


def eval_mode_on_model(
    model_id: str,
    rows: list[dict],
    mode: str,
    verifier: CorpusVerifier,
    tracker: CostTracker,
    workers: int = 16,
) -> dict[str, Any]:
    client = make_openai_client()
    results: list[dict] = []

    def _one(r: dict) -> dict:
        sys_p, usr_p = format_prompt(r)
        resp = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            temperature=0.0,
            max_tokens=2200,
            reasoning_effort="low",
        )
        usage = resp.usage
        pt = int(getattr(usage, "prompt_tokens", 0) or 0)
        ct = int(getattr(usage, "completion_tokens", 0) or 0)
        details = getattr(usage, "prompt_tokens_details", None)
        cached = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
        bill_model = BASE_MODEL if model_id.startswith("tinker://") else model_id
        tracker.record(bill_model, prompt_tokens=pt, cached_tokens=cached, completion_tokens=ct)
        content = resp.choices[0].message.content or ""
        sc = score_row(content, r, verifier)
        sc["is_trap"] = bool(r.get("is_unverified_quote_trap", False))
        sc["bucket"] = r.get("bucket", "qa")
        return sc

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_one, r) for r in rows]
        for fut in tqdm(as_completed(futs), total=len(futs), desc=f"Eval[{mode[:6]}] {model_id[:28]}"):
            try:
                results.append(fut.result())
            except Exception:
                results.append({"passed": False, "reward": -1.0, "is_trap": False, "bucket": "qa", "trap_ok": False, "gold_hit": False, "distractor_free": False, "zero_fabricated_quotes": False, "vol_recall": False})

    n = max(1, len(results))
    traps = [r for r in results if r.get("is_trap")]
    non_traps = [r for r in results if not r.get("is_trap")]

    if mode == "noisy_retrieval":
        return {
            "n_eval": len(results),
            "strict_pass_pct": round(sum(1 for r in results if r["passed"]) / n * 100.0, 2),
            "gold_recall_pct": round(sum(1 for r in non_traps if r.get("gold_hit")) / max(1, len(non_traps)) * 100.0, 2),
            "distractor_free_pct": round(sum(1 for r in results if r.get("distractor_free")) / n * 100.0, 2),
            "trap_acc_pct": round(sum(1 for r in traps if r.get("trap_ok")) / max(1, len(traps)) * 100.0, 2),
            "avg_reward": round(sum(r["reward"] for r in results) / n, 4),
        }
    return {
        "n_eval": len(results),
        "strict_pass_pct": round(sum(1 for r in results if r["passed"]) / n * 100.0, 2),
        "zero_fabricated_quotes_pct": round(sum(1 for r in results if r.get("zero_fabricated_quotes")) / n * 100.0, 2),
        "trap_acc_pct": round(sum(1 for r in traps if r.get("trap_ok")) / max(1, len(traps)) * 100.0, 2),
        "vol_recall_pct": round(sum(1 for r in non_traps if r.get("vol_recall")) / max(1, len(non_traps)) * 100.0, 2),
        "avg_reward": round(sum(r["reward"] for r in results) / n, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="v2 Hard-Mode LoRA training, external export, and benchmark.")
    parser.add_argument("--sft-steps", type=int, default=110)
    parser.add_argument("--sft-batch-size", type=int, default=16)
    parser.add_argument("--sft-lr", type=float, default=5.4e-4)
    parser.add_argument("--rl-steps", type=int, default=24)
    parser.add_argument("--rl-prompts-per-step", type=int, default=8)
    parser.add_argument("--rl-group-size", type=int, default=4)
    parser.add_argument("--rl-lr", type=float, default=6e-5)
    parser.add_argument("--eval-limit", type=int, default=250)
    parser.add_argument("--max-budget-usd", type=float, default=22.0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    V2_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)

    train_mix = [json.loads(l) for l in (V2_DIR / "v2_train_mix.jsonl").open("r", encoding="utf-8") if l.strip()]
    noisy_bench = [json.loads(l) for l in (V2_DIR / "noisy_retrieval_bench.jsonl").open("r", encoding="utf-8") if l.strip()]
    closed_bench = [json.loads(l) for l in (V2_DIR / "closed_book_bench.jsonl").open("r", encoding="utf-8") if l.strip()]

    # Stratified eval sample keeping ALL fact_check rows + balanced slice of others up to eval_limit
    def _strat_slice(items: list[dict], limit: int) -> list[dict]:
        if len(items) <= limit:
            return items
        fc = [r for r in items if r.get("bucket") == "fact_check"]
        rest = [r for r in items if r.get("bucket") != "fact_check"]
        rng_s = random.Random(args.seed)
        rng_s.shuffle(rest)
        return (fc + rest)[:limit]

    noisy_eval = _strat_slice(noisy_bench, args.eval_limit)
    closed_eval = _strat_slice(closed_bench, args.eval_limit)

    verifier = CorpusVerifier()
    tracker = CostTracker("v2_hard_mode", max_budget_usd=args.max_budget_usd)
    sc = tinker.ServiceClient()

    # === STAGE v2-A: Multi-mode SFT ===
    print(f"\n=== Stage v2-A: Multi-Mode SFT on {BASE_MODEL} (steps={args.sft_steps}, bs={args.sft_batch_size}) ===")
    tc = sc.create_lora_training_client(
        base_model=BASE_MODEL,
        rank=32,
        seed=args.seed,
        user_metadata={"project": "vivekananda-v2-hard", "stage": "sft+rl"},
    ).result()
    tokenizer = get_tokenizer(BASE_MODEL)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(BASE_MODEL), tokenizer, model_name=BASE_MODEL)

    rng = random.Random(args.seed)
    order = list(train_mix)
    rng.shuffle(order)
    total_sft = min(args.sft_steps, max(1, len(order) // args.sft_batch_size))
    sft_logs: list[dict] = []

    for step in range(total_sft):
        tracker.check_budget()
        batch = order[step * args.sft_batch_size : (step + 1) * args.sft_batch_size]
        datums: list[tinker.Datum] = []
        step_toks = 0
        for r in batch:
            sys_p, usr_p = format_prompt(r)
            msgs = [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": usr_p},
                {"role": "assistant", "content": format_target(r)},
            ]
            mi, w = renderer.build_supervised_example(msgs)
            d = datum_from_model_input_weights(mi, w, max_length=6144)
            datums.append(d)
            step_toks += int(d.model_input.length)

        warmup = max(2, int(total_sft * 0.05))
        if step < warmup:
            cur_lr = args.sft_lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, total_sft - warmup)
            cur_lr = args.sft_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

        fb_fut = tc.forward_backward(datums, loss_fn="cross_entropy")
        opt_fut = tc.optim_step(tinker.AdamParams(learning_rate=cur_lr, beta1=0.9, beta2=0.95, eps=1e-8))
        fb_res = fb_fut.result()
        opt_fut.result()

        nll = float(compute_mean_nll([o["logprobs"] for o in fb_res.loss_fn_outputs], [d.loss_fn_inputs["weights"] for d in datums]))
        tracker.record(BASE_MODEL, train_tokens=step_toks)
        sft_logs.append({"step": step, "nll": round(nll, 4), "tokens": step_toks})
        if step % 10 == 0 or step == total_sft - 1:
            print(f"  v2 SFT {step+1}/{total_sft} | nll={nll:.4f} | lr={cur_lr:.2e} | cum_usd=${tracker.total_usd:.2f}")

    tc.save_state(name="vivekananda_v2_sft_state").result()
    sft_ckpt = tc.save_weights_for_sampler(name="vivekananda_v2_sft_final").result().path
    print(f"Saved v2 SFT sampler: {sft_ckpt}")

    # === STAGE v2-B: Verifier-Guided StableReinforce RL (Noisy + Closed-Book Mix) ===
    print(f"\n=== Stage v2-B: Verifier-Guided StableReinforce RL ({args.rl_steps} steps) ===")
    noisy_pool = [r for r in train_mix if r.get("eval_mode") == "noisy_retrieval"]
    closed_pool = [r for r in train_mix if r.get("eval_mode") == "closed_book"]
    rng.shuffle(noisy_pool)
    rng.shuffle(closed_pool)

    stop_seqs = renderer.get_stop_sequences()
    sp = tinker.SamplingParams(max_tokens=1800, temperature=0.75, stop=stop_seqs)
    rl_logs: list[dict] = []

    for step in range(args.rl_steps):
        tracker.check_budget()
        # 5 noisy-retrieval + 3 closed-book per 8-prompt step
        n_noisy = max(1, int(round(args.rl_prompts_per_step * 0.625)))
        n_closed = args.rl_prompts_per_step - n_noisy
        batch = [noisy_pool[(step * n_noisy + i) % len(noisy_pool)] for i in range(n_noisy)] + [
            closed_pool[(step * n_closed + i) % len(closed_pool)] for i in range(n_closed)
        ]

        sampler = tc.save_weights_and_get_sampling_client(record_stability_info=True).result()
        prompt_inputs: list[tinker.ModelInput] = []
        futs = []
        for r in batch:
            sys_p, usr_p = format_prompt(r)
            mi = renderer.build_generation_prompt([{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}])
            prompt_inputs.append(mi)
            futs.append(sampler.sample(prompt=mi, num_samples=args.rl_group_size, sampling_params=sp))

        datums = []
        step_r: list[float] = []
        step_pass = 0
        step_tot = 0
        p_toks = 0
        s_toks = 0
        t_toks = 0

        for r, mi, fut in zip(batch, prompt_inputs, futs):
            sres = fut.result()
            p_toks += int(mi.length)
            g_rewards: list[float] = []
            for seq in sres.sequences:
                s_toks += len(seq.tokens)
                msg, _ = renderer.parse_response(seq.tokens)
                sc_res = score_row(renderers.get_text_content(msg), r, verifier)
                g_rewards.append(sc_res["reward"])
                step_r.append(sc_res["reward"])
                step_tot += 1
                if sc_res["passed"]:
                    step_pass += 1

            mean_r = sum(g_rewards) / max(1, len(g_rewards))
            if all(abs(gr - mean_r) < 1e-6 for gr in g_rewards):
                continue

            ob_tokens = mi.to_ints()
            ob_len = len(ob_tokens)
            for seq, gr in zip(sres.sequences, g_rewards):
                adv = gr - mean_r
                ac_tokens = list(seq.tokens)
                ac_lps = list(seq.logprobs or [])
                if not ac_tokens or len(ac_lps) != len(ac_tokens):
                    continue
                full_t = ob_tokens + ac_tokens
                datum = tinker.Datum(
                    model_input=tinker.ModelInput.from_ints(full_t[:-1]),
                    loss_fn_inputs={
                        "target_tokens": TensorData.from_torch(torch.tensor(full_t[1:], dtype=torch.long)),
                        "logprobs": TensorData.from_torch(torch.tensor(([0.0] * ob_len + ac_lps)[1:], dtype=torch.float32)),
                        "advantages": TensorData.from_torch(torch.tensor(([0.0] * ob_len + [adv] * len(ac_tokens))[1:], dtype=torch.float32)),
                    },
                )
                seq_id = getattr(seq, "sequence_id", None)
                if seq_id and ob_len > 1:
                    mi_spans = (
                        [
                            tinker.PromptProvenanceSpan(sequence_id=seq_id, offset=0, length=ob_len),
                            tinker.SampledProvenanceSpan(sequence_id=seq_id, length=len(ac_tokens) - 1),
                        ]
                        if len(ac_tokens) > 1
                        else [tinker.PromptProvenanceSpan(sequence_id=seq_id, offset=0, length=ob_len)]
                    )
                    lf_spans = [
                        tinker.PromptProvenanceSpan(sequence_id=seq_id, offset=1, length=ob_len - 1),
                        tinker.SampledProvenanceSpan(sequence_id=seq_id, length=len(ac_tokens)),
                    ]
                    datum = datum.with_provenance(model_input=mi_spans, loss_fn_inputs=lf_spans)
                datums.append(datum)
                t_toks += len(full_t) - 1

        tracker.record(BASE_MODEL, prompt_tokens=p_toks, completion_tokens=s_toks)
        if datums:
            fb_f = tc.forward_backward(datums, loss_fn="stable_reinforce")
            opt_f = tc.optim_step(tinker.AdamParams(learning_rate=args.rl_lr, beta1=0.9, beta2=0.95, eps=1e-8))
            fb_f.result()
            opt_f.result()
            tracker.record(BASE_MODEL, train_tokens=t_toks)

        avg_r = sum(step_r) / max(1, len(step_r))
        pass_pct = step_pass / max(1, step_tot) * 100.0
        rl_logs.append({"step": step, "avg_r": round(avg_r, 4), "pass_pct": round(pass_pct, 2), "datums": len(datums)})
        print(f"  v2 RL {step+1}/{args.rl_steps} | avg_r={avg_r:.3f} | pass={pass_pct:.1f}% | datums={len(datums)} | cum_usd=${tracker.total_usd:.2f}")

    # Save sampler checkpoint + downloadable external weights!
    rl_ckpt = tc.save_weights_for_sampler(name="vivekananda_v2_1_rl_final").result().path
    ext_ckpt = tc.save_weights_external(name="vivekananda_v2_1_rl_external").result().path
    print(f"Saved v2.1 RL sampler: {rl_ckpt}")
    print(f"Saved v2.1 RL downloadable external weights: {ext_ckpt}")

    # === STAGE v2-C: Download External LoRA Weights ===
    downloaded_dir = None
    try:
        raw_dl = ADAPTERS_DIR / "tinker_archive_v2_1"
        downloaded_dir = tc_weights.download(tinker_path=ext_ckpt, output_dir=str(raw_dl))
        print(f"Downloaded external LoRA archive to: {downloaded_dir}")
    except Exception as exc:
        print(f"Warning: external weights download error: {exc}")

    # === STAGE v2-D: Head-to-Head Hard-Mode Evaluation ===
    # Reuse already-computed Base Inkling-2-Mini & Base Inkling-2-Small baselines from previous summary if present
    prev_summary = json.loads((V2_DIR / "summary.json").read_text(encoding="utf-8")) if (V2_DIR / "summary.json").exists() else {}
    eval_results: dict[str, dict[str, Any]] = {
        "noisy_retrieval": dict(prev_summary.get("eval_results", {}).get("noisy_retrieval", {})),
        "closed_book": dict(prev_summary.get("eval_results", {}).get("closed_book", {})),
    }
    print(f"\n=== Stage v2-D: Evaluating v2.1 SFT+RL LoRA on Noisy-Retrieval ({len(noisy_eval)}) + Closed-Book ({len(closed_eval)}) ===")
    models_to_eval = [
        ("v2.1 SFT+RL Inkling-2-Mini LoRA", rl_ckpt),
    ]
    if "Base Inkling-2-Mini (26B looped)" not in eval_results["noisy_retrieval"]:
        models_to_eval.insert(0, ("Base Inkling-2-Mini (26B looped)", BASE_MODEL))
    if "Base Inkling-2-Small (594B)" not in eval_results["noisy_retrieval"]:
        models_to_eval.append(("Base Inkling-2-Small (594B)", FRONTIER_MODEL))
    for mode_name, eval_rows in [("noisy_retrieval", noisy_eval), ("closed_book", closed_eval)]:
        for label, mid in models_to_eval:
            res = eval_mode_on_model(mid, eval_rows, mode_name, verifier, tracker, workers=16)
            eval_results[mode_name][label] = res
            print(f"  [{mode_name}] {label}: {json.dumps(res)}")

    summary = {
        "base_model": BASE_MODEL,
        "sft_checkpoint": sft_ckpt,
        "rl_checkpoint": rl_ckpt,
        "external_checkpoint": ext_ckpt,
        "downloaded_dir": downloaded_dir,
        "eval_results": eval_results,
        "sft_logs": sft_logs,
        "rl_logs": rl_logs,
        "cost": tracker.summary(),
    }
    (V2_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== V2 HARD-MODE SUMMARY ===")
    print(json.dumps({"rl_ckpt": rl_ckpt, "ext_ckpt": ext_ckpt, "eval_results": eval_results, "cost": tracker.summary()}, indent=2))


if __name__ == "__main__":
    main()
