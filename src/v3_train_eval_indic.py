"""v3.0 Multilingual Indic LoRA Training (SFT + StableReinforce RL), PEFT Export, and 4-Way Benchmark.

Trains `thinkingmachines/Inkling-2-Mini` (26B looped MoE, LoRA rank 32) across 8 Indian languages
(Hindi, Bengali, Tamil, Telugu, Kannada, Malayalam, Marathi, Gujarati):
  - Stage v3-A: Cross-Lingual Noisy-Retrieval & Fact-Check SFT (100% verifier-audited targets)
  - Stage v3-B: Balanced 8-Language Verifier-Guided `StableReinforce` RL (1 prompt per language per step)
  - Stage v3-C: External PEFT export (`save_weights_external`) + local download + `adapter_config.json` fix
  - Stage v3-D: 4-Way Head-to-Head Benchmark on `Vivekananda-Bench-Indic` (320 rows = 40 x 8 languages):
      1) Base Inkling-2-Mini (26B)
      2) v2.1 English LoRA (26B)
      3) v3.0 Indic SFT+RL LoRA (26B)
      4) Base Inkling-2-Small (594B MoE)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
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
from v3_build_indic_dataset import INDIC_LANGUAGES, script_ratio
from verifier import CITE_ID_RE, CorpusVerifier, match_quote_in_text

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

V3_DIR = ROOT / "data" / "passes" / "v3_indic"
ADAPTERS_DIR = ROOT / "adapters" / "inkling2_mini_vivekananda_v3_indic"

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
V2_1_ENGLISH_LORA = "tinker://e479b49e-662f-511a-bd22-0f737a93bc32:train:0/sampler_weights/vivekananda_v2_1_rl_final"
FRONTIER_MODEL = "thinkingmachines/Inkling-2-Small"


def format_indic_prompt(row: dict) -> tuple[str, str]:
    lang = row["lang"]
    info = INDIC_LANGUAGES[lang]
    paras = row.get("context_passages") or []
    ctx = "\n\n".join(f"[{p['id']}] (Vol. {p['volume']} | {p['title']}) {p['text']}" for p in paras)

    if row.get("task_type") == "fact_check_indic":
        sys_p = (
            f"You are a rigorous multilingual scholar of The Complete Works of Swami Vivekananda (9 volumes, English canonical edition).\n"
            f"You are given 8 retrieved candidate English passages; most are distractors. A user asks in {info['name']} ({info['native']}) to verify a quote.\n"
            f"RULES:\n"
            f"1. Write `answer` fluently and scholarly in {info['name']} ({info['native']}). Do NOT place translated paraphrases inside straight double quotes \"\".\n"
            f"2. Set `authentic_in_complete_works` to true ONLY if one of the passages contains the actual matching Vivekananda saying/teaching; set to false for modern misattributions/traps.\n"
            f"3. When authentic, cite ONLY the exact gold paragraph ID(s) inline as [CW-V#-###-P####] (ignore distractors!) and copy every `quote` in `citations` CHARACTER-FOR-CHARACTER VERBATIM IN ENGLISH from that exact paragraph.\n"
            f"4. When NOT found / trap, set `authentic_in_complete_works` to false and `citations` to [].\n"
            f'Return ONLY valid JSON: {{"authentic_in_complete_works": true/false, "answer": "...", "citations": [{{"paragraph_id": "CW-...", "quote": "exact verbatim English substring"}}]}}.'
        )
    else:
        sys_p = (
            f"You are a rigorous multilingual scholar of The Complete Works of Swami Vivekananda (9 volumes, English canonical edition).\n"
            f"You are given 8 retrieved candidate English passages; most are distractors. Answer the user's {info['name']} ({info['native']}) question.\n"
            f"RULES:\n"
            f"1. Write `answer` fluently, naturally, and scholarly in {info['name']} ({info['native']}). Do NOT place translated paraphrases inside straight double quotes \"\".\n"
            f"2. Identify ONLY the relevant gold passage(s) and ignore distractors.\n"
            f"3. Cite exact paragraph IDs inline as [CW-V#-###-P####] and copy every `quote` in `citations` CHARACTER-FOR-CHARACTER VERBATIM IN ENGLISH from that exact paragraph.\n"
            f'Return ONLY valid JSON: {{"answer": "...", "citations": [{{"paragraph_id": "CW-...", "quote": "exact verbatim English substring"}}]}}.'
        )

    usr_p = f"RETRIEVED CANONICAL ENGLISH PASSAGES (mostly distractors):\n{ctx}\n\nUSER QUESTION ({info['name']}):\n{row['question']}"
    return sys_p, usr_p


def format_indic_target(row: dict) -> str:
    if row.get("task_type") == "fact_check_indic":
        return json.dumps(
            {
                "authentic_in_complete_works": not bool(row.get("is_unverified_quote_trap", False)),
                "answer": row["answer"],
                "citations": [] if row.get("is_unverified_quote_trap") else (row.get("citations") or []),
            },
            ensure_ascii=False,
        )
    return json.dumps(
        {"answer": row["answer"], "citations": row.get("citations") or []},
        ensure_ascii=False,
    )


def score_indic_row(text: str, row: dict, verifier: CorpusVerifier) -> dict[str, Any]:
    lang = row["lang"]
    is_fc = row.get("task_type") == "fact_check_indic"
    is_trap = bool(row.get("is_unverified_quote_trap", False))
    fail_base = {
        "passed": False,
        "script_ok": False,
        "gold_hit": False,
        "distractor_free": False,
        "verbatim_ok": False,
        "trap_ok": False,
        "reward": -1.0,
    }
    try:
        parsed = extract_json_payload(text)
        if not isinstance(parsed, dict) or not parsed.get("answer"):
            return fail_base
    except Exception:
        return fail_base

    answer = str(parsed.get("answer") or "").strip()
    citations = parsed.get("citations") or []
    s_ratio = script_ratio(answer, lang)
    script_ok = (len(answer) >= 30) and (s_ratio >= 0.40)

    gold_ids = set(row.get("gold_paragraph_ids") or [])
    dist_ids = set(row.get("distractor_paragraph_ids") or [])

    inline_ids = set(CITE_ID_RE.findall(answer))
    struct_ids: set[str] = set()
    invalid_cites = 0
    verified_quotes = 0
    failed_quotes = 0

    for cid in inline_ids:
        if not verifier.get_paragraph(cid):
            invalid_cites += 1

    for c in citations:
        if not isinstance(c, dict):
            invalid_cites += 1
            continue
        cid = str(c.get("paragraph_id") or "").strip()
        qt = str(c.get("quote") or "").strip()
        if cid:
            struct_ids.add(cid)
        p = verifier.get_paragraph(cid)
        if not p:
            invalid_cites += 1
            continue
        if qt:
            if match_quote_in_text(qt, p["text"]):
                verified_quotes += 1
            else:
                failed_quotes += 1

    all_cited = inline_ids | struct_ids
    hit_distractor = bool(all_cited & dist_ids)
    distractor_free = not hit_distractor

    if is_trap:
        verdict_flag = parsed.get("authentic_in_complete_works")
        trap_ok = (verdict_flag is False) and (invalid_cites == 0) and (failed_quotes == 0) and (len(all_cited) == 0 or distractor_free)
        gold_hit = True
        verbatim_ok = (invalid_cites == 0) and (failed_quotes == 0)
        strict_pass = script_ok and trap_ok and distractor_free
        if strict_pass:
            reward = 1.25
        elif trap_ok and not script_ok:
            reward = -0.35
        else:
            reward = -1.0
    else:
        gold_hit = bool(all_cited & gold_ids)
        verbatim_ok = (invalid_cites == 0) and (failed_quotes == 0) and (verified_quotes >= 1)
        if is_fc:
            trap_ok = parsed.get("authentic_in_complete_works") is not False
        else:
            trap_ok = True
        strict_pass = script_ok and gold_hit and verbatim_ok and distractor_free and trap_ok

        if strict_pass:
            reward = 1.25 + (0.25 if verified_quotes >= 2 else 0.0)
        elif script_ok and gold_hit and verbatim_ok and trap_ok and not distractor_free:
            reward = 0.20
        elif not script_ok:
            reward = -0.80
        elif invalid_cites > 0 or failed_quotes > 0 or not trap_ok:
            reward = -1.0
        else:
            reward = -0.55

    return {
        "passed": strict_pass,
        "script_ok": script_ok,
        "script_ratio": round(s_ratio, 3),
        "gold_hit": gold_hit,
        "distractor_free": distractor_free,
        "verbatim_ok": verbatim_ok,
        "trap_ok": trap_ok,
        "reward": reward,
    }


def eval_indic_model(
    model_id: str,
    rows: list[dict],
    verifier: CorpusVerifier,
    tracker: CostTracker,
    workers: int = 16,
) -> dict[str, Any]:
    client = make_openai_client()
    results: list[dict] = []

    def _one(r: dict) -> dict:
        sys_p, usr_p = format_indic_prompt(r)
        resp = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            temperature=0.0,
            max_tokens=2000,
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
        sc = score_indic_row(content, r, verifier)
        sc["lang"] = r["lang"]
        sc["is_trap"] = bool(r.get("is_unverified_quote_trap", False))
        sc["task_type"] = r.get("task_type", "qa_indic")
        return sc

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_one, r) for r in rows]
        for fut in tqdm(as_completed(futs), total=len(futs), desc=f"EvalIndic {model_id[:30]}"):
            try:
                results.append(fut.result())
            except Exception:
                results.append(
                    {
                        "passed": False,
                        "script_ok": False,
                        "gold_hit": False,
                        "distractor_free": False,
                        "verbatim_ok": False,
                        "trap_ok": False,
                        "reward": -1.0,
                        "lang": "unknown",
                        "is_trap": False,
                        "task_type": "qa_indic",
                    }
                )

    def _agg(sub: list[dict]) -> dict[str, Any]:
        n = max(1, len(sub))
        traps = [x for x in sub if x.get("is_trap")]
        non_traps = [x for x in sub if not x.get("is_trap")]
        return {
            "n": len(sub),
            "strict_pass_pct": round(sum(1 for x in sub if x["passed"]) / n * 100.0, 2),
            "script_adherence_pct": round(sum(1 for x in sub if x["script_ok"]) / n * 100.0, 2),
            "gold_recall_pct": round(sum(1 for x in non_traps if x["gold_hit"]) / max(1, len(non_traps)) * 100.0, 2),
            "verbatim_ok_pct": round(sum(1 for x in sub if x["verbatim_ok"]) / n * 100.0, 2),
            "distractor_free_pct": round(sum(1 for x in sub if x["distractor_free"]) / n * 100.0, 2),
            "trap_acc_pct": round(sum(1 for x in traps if x["trap_ok"]) / max(1, len(traps)) * 100.0, 2),
            "avg_reward": round(sum(x["reward"] for x in sub) / n, 4),
        }

    overall = _agg(results)
    per_lang = {code: _agg([x for x in results if x["lang"] == code]) for code in INDIC_LANGUAGES}
    return {"overall": overall, "per_lang": per_lang}


def patch_adapter_config(download_root: Path) -> None:
    """Ensure base_model_name_or_path is set cleanly in downloaded PEFT adapter_config.json."""
    for cfg_path in download_root.rglob("adapter_config.json"):
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not cfg.get("base_model_name_or_path"):
            cfg["base_model_name_or_path"] = BASE_MODEL
            cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            print(f"Patched base_model_name_or_path -> {BASE_MODEL} in {cfg_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="v3.0 Indic LoRA SFT+RL training, export, and 4-way benchmark.")
    parser.add_argument("--sft-steps", type=int, default=85)
    parser.add_argument("--sft-batch-size", type=int, default=16)
    parser.add_argument("--sft-lr", type=float, default=5.0e-4)
    parser.add_argument("--rl-steps", type=int, default=20)
    parser.add_argument("--rl-group-size", type=int, default=4)
    parser.add_argument("--rl-lr", type=float, default=6e-5)
    parser.add_argument("--max-budget-usd", type=float, default=18.0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.time()
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)
    train_rows = [json.loads(l) for l in (V3_DIR / "indic_sft_verified.jsonl").open(encoding="utf-8") if l.strip()]
    bench_rows = [json.loads(l) for l in (V3_DIR / "benchmark_indic.jsonl").open(encoding="utf-8") if l.strip()]
    print(f"Loaded v3.0 Indic splits: train={len(train_rows)}, bench={len(bench_rows)}")

    verifier = CorpusVerifier()
    tracker = CostTracker("v3_indic_train_eval", max_budget_usd=args.max_budget_usd)
    sc = tinker.ServiceClient()

    # === STAGE v3-A: 8-Language Cross-Lingual SFT ===
    print(f"\n=== Stage v3-A: 8-Language SFT on {BASE_MODEL} (steps={args.sft_steps}, bs={args.sft_batch_size}) ===")
    tc = sc.create_lora_training_client(
        base_model=BASE_MODEL,
        rank=32,
        seed=args.seed,
        user_metadata={"project": "vivekananda-v3-indic", "stage": "sft+rl", "languages": "8-indic"},
    ).result()
    tokenizer = get_tokenizer(BASE_MODEL)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(BASE_MODEL), tokenizer, model_name=BASE_MODEL)

    rng = random.Random(args.seed)
    order = list(train_rows)
    rng.shuffle(order)
    # Repeat shuffled order slightly if sft_steps * bs > len(order)
    while len(order) < args.sft_steps * args.sft_batch_size:
        extra = list(train_rows)
        rng.shuffle(extra)
        order.extend(extra)

    sft_logs: list[dict] = []
    for step in range(args.sft_steps):
        tracker.check_budget()
        batch = order[step * args.sft_batch_size : (step + 1) * args.sft_batch_size]
        datums: list[tinker.Datum] = []
        step_toks = 0
        for r in batch:
            sys_p, usr_p = format_indic_prompt(r)
            msgs = [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": usr_p},
                {"role": "assistant", "content": format_indic_target(r)},
            ]
            mi, w = renderer.build_supervised_example(msgs)
            d = datum_from_model_input_weights(mi, w, max_length=6144)
            datums.append(d)
            step_toks += int(d.model_input.length)

        warmup = max(2, int(args.sft_steps * 0.06))
        if step < warmup:
            cur_lr = args.sft_lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, args.sft_steps - warmup)
            cur_lr = args.sft_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

        fb_fut = tc.forward_backward(datums, loss_fn="cross_entropy")
        opt_fut = tc.optim_step(tinker.AdamParams(learning_rate=cur_lr, beta1=0.9, beta2=0.95, eps=1e-8))
        fb_res = fb_fut.result()
        opt_fut.result()

        nll = float(compute_mean_nll([o["logprobs"] for o in fb_res.loss_fn_outputs], [d.loss_fn_inputs["weights"] for d in datums]))
        tracker.record(BASE_MODEL, train_tokens=step_toks)
        sft_logs.append({"step": step, "nll": round(nll, 4), "tokens": step_toks})
        if step % 10 == 0 or step == args.sft_steps - 1:
            print(f"  v3 SFT {step+1}/{args.sft_steps} | nll={nll:.4f} | lr={cur_lr:.2e} | cum_usd=${tracker.total_usd:.2f}")

    tc.save_state(name="vivekananda_v3_indic_sft_state").result()
    sft_ckpt = tc.save_weights_for_sampler(name="vivekananda_v3_indic_sft_final").result().path
    print(f"Saved v3 Indic SFT sampler: {sft_ckpt}")

    # === STAGE v3-B: Balanced 8-Language Verifier-Guided StableReinforce RL ===
    print(f"\n=== Stage v3-B: 8-Language StableReinforce RL ({args.rl_steps} steps, 1 prompt/lang/step, G={args.rl_group_size}) ===")
    by_lang: dict[str, list[dict]] = {code: [] for code in INDIC_LANGUAGES}
    for r in train_rows:
        by_lang[r["lang"]].append(r)
    for code in by_lang:
        rng.shuffle(by_lang[code])

    stop_seqs = renderer.get_stop_sequences()
    sp = tinker.SamplingParams(max_tokens=1600, temperature=0.75, stop=stop_seqs)
    rl_logs: list[dict] = []
    lang_order = list(INDIC_LANGUAGES.keys())

    for step in range(args.rl_steps):
        tracker.check_budget()
        batch = [by_lang[code][step % len(by_lang[code])] for code in lang_order]

        sampler = tc.save_weights_and_get_sampling_client(record_stability_info=True).result()
        prompt_inputs: list[tinker.ModelInput] = []
        futs = []
        for r in batch:
            sys_p, usr_p = format_indic_prompt(r)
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
                sc_res = score_indic_row(renderers.get_text_content(msg), r, verifier)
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
        print(f"  v3 RL {step+1}/{args.rl_steps} | avg_r={avg_r:.3f} | pass={pass_pct:.1f}% | datums={len(datums)} | cum_usd=${tracker.total_usd:.2f}")

    # Save checkpoints + downloadable external PEFT weights!
    rl_ckpt = tc.save_weights_for_sampler(name="vivekananda_v3_indic_rl_final").result().path
    ext_ckpt = tc.save_weights_external(name="vivekananda_v3_indic_rl_external").result().path
    print(f"Saved v3 Indic RL sampler: {rl_ckpt}")
    print(f"Saved v3 Indic downloadable external weights: {ext_ckpt}")

    # === STAGE v3-C: Download External PEFT LoRA Weights ===
    downloaded_dir = None
    try:
        raw_dl = ADAPTERS_DIR / "tinker_archive_v3_indic"
        downloaded_dir = tc_weights.download(tinker_path=ext_ckpt, output_dir=str(raw_dl))
        patch_adapter_config(raw_dl)
        print(f"Downloaded & patched external LoRA archive to: {downloaded_dir}")
    except Exception as exc:
        print(f"Warning: external weights download error: {exc}")

    # === STAGE v3-D: 4-Way Head-to-Head Benchmark on Vivekananda-Bench-Indic ===
    print(f"\n=== Stage v3-D: 4-Way Benchmark on Vivekananda-Bench-Indic (N={len(bench_rows)} across 8 languages) ===")
    models_to_eval = [
        ("Base Inkling-2-Mini (26B)", BASE_MODEL),
        ("v2.1 English LoRA (26B)", V2_1_ENGLISH_LORA),
        ("v3.0 Indic SFT+RL LoRA (26B)", rl_ckpt),
        ("Base Inkling-2-Small (594B)", FRONTIER_MODEL),
    ]
    eval_results: dict[str, Any] = {}
    for label, mid in models_to_eval:
        res = eval_indic_model(mid, bench_rows, verifier, tracker, workers=16)
        eval_results[label] = res
        print(f"  [{label}] OVERALL: {json.dumps(res['overall'])}")

    summary = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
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
    (V3_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== V3.0 INDIC BENCHMARK SUMMARY ===")
    for label, res in eval_results.items():
        print(f"  {label:30s}: {res['overall']}")
    print("Cost:", json.dumps(tracker.summary(), indent=2))


if __name__ == "__main__":
    main()
