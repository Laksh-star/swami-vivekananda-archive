"""Pass 5: Train a citation-faithful Inkling-2-Mini LoRA (SFT + Verifier-Guided RL)
and benchmark Base vs. SFT vs. SFT+RL vs. 594B Inkling-2-Small on Vivekananda-Bench.

Uses:
  - Tinker TrainingClient (LoRA rank 32, Dimuon optimizer for SFT, AdamW/StableReinforce for RL)
  - tml_v0 renderer for thinkingmachines/Inkling-2-Mini
  - Deterministic CorpusVerifier as the live RL reward function
  - tinker_cookbook.weights.download to export the winning local LoRA checkpoint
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
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.supervised.common import (
    compute_mean_nll,
    create_rightshifted_model_input_and_leftshifted_targets,
    datum_from_model_input_weights,
)
from tqdm import tqdm

from tinker_client import CostTracker, extract_json_payload, make_openai_client
from verifier import CITE_ID_RE, CorpusVerifier

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

PASS4_DIR = ROOT / "data" / "passes" / "pass4_dpo_bench"
OUT_DIR = ROOT / "data" / "passes" / "pass5_train_eval"
ADAPTERS_DIR = ROOT / "adapters"

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
FRONTIER_BASELINE = "thinkingmachines/Inkling-2-Small"

EVAL_SYS = """You are a rigorous scholar of The Complete Works of Swami Vivekananda.
Answer strictly from the provided canonical paragraphs. Cite paragraph IDs inline as [CW-V#-###-P####] and quote character-for-character verbatim.
If asked to verify a quote that does NOT appear verbatim in the Complete Works, explicitly state it is not found verbatim in the Complete Works and never fabricate a quote or citation.
Return ONLY valid JSON: {"answer": "...", "citations": [{"paragraph_id": "CW-...", "quote": "exact verbatim quote"}]}."""


def format_user_turn(row: dict) -> str:
    paras = row.get("context_passages") or []
    ctx = "\n\n".join(
        f"[{p['id']}] (Vol. {p['volume']} | {p['title']}) {p['text']}" for p in paras
    )
    return f"CANONICAL PASSAGES:\n{ctx}\n\nQUESTION:\n{row['question']}"


def format_assistant_target(row: dict) -> str:
    payload = {
        "answer": row["answer"],
        "citations": row.get("citations") or [],
    }
    return json.dumps(payload, ensure_ascii=False)


def score_generation(text: str, row: dict, verifier: CorpusVerifier) -> dict[str, Any]:
    """Deterministic reward & eval metrics for one model completion."""
    try:
        parsed = extract_json_payload(text)
        if not isinstance(parsed, dict) or not parsed.get("answer"):
            return {
                "passed": False,
                "json_valid": False,
                "exact_citation": False,
                "trap_correct": False,
                "reward": -1.0,
                "errors": ["Invalid or empty JSON payload"],
            }
    except Exception as exc:
        return {
            "passed": False,
            "json_valid": False,
            "exact_citation": False,
            "trap_correct": False,
            "reward": -1.0,
            "errors": [f"JSON parse failed: {exc}"],
        }

    cand = {
        "bucket": row.get("bucket", "qa"),
        "is_unverified_quote_trap": bool(row.get("is_unverified_quote_trap", False)),
        "tested_quote": row.get("tested_quote"),
        "question": row["question"],
        "answer": str(parsed.get("answer", "")),
        "citations": parsed.get("citations") or [],
    }
    audit = verifier.audit_row(cand)
    is_trap = bool(row.get("is_unverified_quote_trap", False))
    exact_cite = (audit.valid_citations > 0 and audit.verified_quotes > 0 and not audit.invalid_citations and not audit.failed_quotes)
    trap_ok = audit.passed if is_trap else True

    # Shaped RL reward in [-1.0, +1.5]
    if audit.passed:
        reward = 1.0 + (0.25 if audit.verified_quotes >= 2 else 0.0)
        if row.get("bucket") == "cross_volume":
            reward += 0.25
    else:
        reward = -0.3
        if audit.invalid_citations or audit.failed_quotes:
            reward = -1.0
        elif is_trap:
            reward = -0.9

    return {
        "passed": audit.passed,
        "json_valid": True,
        "exact_citation": exact_cite if not is_trap else trap_ok,
        "trap_correct": trap_ok,
        "reward": reward,
        "errors": audit.errors,
    }


def run_sft_stage(
    service_client: tinker.ServiceClient,
    sft_rows: list[dict],
    tracker: CostTracker,
    base_model: str,
    rank: int,
    max_steps: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> tuple[tinker.TrainingClient, Any, str, list[dict]]:
    """Stage 5A: LoRA SFT warm-start using Tinker's AdamW (stable across SFT + RL handoff)."""
    print(f"\n--- Stage 5A: SFT Warm-Start on {base_model} (rank={rank}, max_steps={max_steps}, bs={batch_size}) ---")
    tc = service_client.create_lora_training_client(
        base_model=base_model,
        rank=rank,
        seed=seed,
        user_metadata={"project": "vivekananda-verified", "stage": "sft"},
    ).result()
    tokenizer = get_tokenizer(base_model)
    renderer_name = model_info.get_recommended_renderer_name(base_model)
    renderer = renderers.get_renderer(renderer_name, tokenizer, model_name=base_model)

    rng = random.Random(seed)
    order = list(sft_rows)
    rng.shuffle(order)

    total_batches = min(max_steps, max(1, len(order) // batch_size))
    logs: list[dict] = []

    for step in range(total_batches):
        tracker.check_budget()
        batch_rows = order[step * batch_size : (step + 1) * batch_size]
        datums: list[tinker.Datum] = []
        step_tokens = 0
        for r in batch_rows:
            messages = [
                {"role": "system", "content": EVAL_SYS},
                {"role": "user", "content": format_user_turn(r)},
                {"role": "assistant", "content": format_assistant_target(r)},
            ]
            mi, w = renderer.build_supervised_example(messages)
            d = datum_from_model_input_weights(mi, w, max_length=4096)
            datums.append(d)
            step_tokens += int(d.model_input.length)

        # Cosine LR schedule with 5% warmup
        warmup = max(2, int(total_batches * 0.05))
        if step < warmup:
            cur_lr = lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, total_batches - warmup)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

        fb_fut = tc.forward_backward(datums, loss_fn="cross_entropy")
        opt_fut = tc.optim_step(tinker.AdamParams(learning_rate=cur_lr, beta1=0.9, beta2=0.95, eps=1e-8))
        fb_res = fb_fut.result()
        opt_fut.result()

        logprobs = [out["logprobs"] for out in fb_res.loss_fn_outputs]
        weights = [d.loss_fn_inputs["weights"] for d in datums]
        nll = float(compute_mean_nll(logprobs, weights))
        tracker.record(base_model, train_tokens=step_tokens)
        logs.append({"step": step, "nll": round(nll, 4), "lr": round(cur_lr, 7), "tokens": step_tokens})
        if step % 10 == 0 or step == total_batches - 1:
            print(f"  SFT step {step+1}/{total_batches} | nll={nll:.4f} | lr={cur_lr:.2e} | cum_usd=${tracker.total_usd:.2f}")

    tc.save_state(name="vivekananda_sft_state").result()
    save_res = tc.save_weights_for_sampler(name="vivekananda_sft_final").result()
    sft_ckpt = save_res.path
    print(f"Saved SFT sampler checkpoint: {sft_ckpt}")
    return tc, renderer, sft_ckpt, logs


def run_rl_stage(
    tc: tinker.TrainingClient,
    renderer: Any,
    rl_pool: list[dict],
    verifier: CorpusVerifier,
    tracker: CostTracker,
    base_model: str,
    rl_steps: int,
    prompts_per_step: int,
    group_size: int,
    rl_lr: float,
    seed: int,
) -> tuple[str, list[dict]]:
    """Stage 5B: Live Verifier-Guided RL (StableReinforce) directly optimizing verbatim citation accuracy."""
    print(f"\n--- Stage 5B: Verifier-Guided RL ({rl_steps} steps x {prompts_per_step} prompts x G={group_size}) ---")
    rng = random.Random(seed + 99)
    # Prioritize harder cross_volume & fact_check rows + mixed qa
    hard = [r for r in rl_pool if r.get("bucket") in ("cross_volume", "fact_check")]
    other = [r for r in rl_pool if r.get("bucket") not in ("cross_volume", "fact_check")]
    rng.shuffle(hard)
    rng.shuffle(other)
    ordered = hard + other

    stop_seqs = renderer.get_stop_sequences()
    sampling_params = tinker.SamplingParams(
        max_tokens=2048,
        temperature=0.75,
        stop=stop_seqs,
    )
    logs: list[dict] = []

    for step in range(rl_steps):
        tracker.check_budget()
        batch = [ordered[(step * prompts_per_step + i) % len(ordered)] for i in range(prompts_per_step)]
        sampler = tc.save_weights_and_get_sampling_client(record_stability_info=True).result()

        # Launch all group rollouts in parallel via Tinker async futures
        prompt_inputs: list[tinker.ModelInput] = []
        sample_futs = []
        for r in batch:
            msgs = [
                {"role": "system", "content": EVAL_SYS},
                {"role": "user", "content": format_user_turn(r)},
            ]
            mi = renderer.build_generation_prompt(msgs)
            prompt_inputs.append(mi)
            sample_futs.append(sampler.sample(prompt=mi, num_samples=group_size, sampling_params=sampling_params))

        datums: list[tinker.Datum] = []
        step_rewards: list[float] = []
        step_passes = 0
        step_total = 0
        prefill_toks = 0
        sample_toks = 0
        train_toks = 0

        for r, mi, fut in zip(batch, prompt_inputs, sample_futs):
            sres = fut.result()
            prefill_toks += int(mi.length)
            group_rewards: list[float] = []
            group_seqs = sres.sequences

            for seq in group_seqs:
                sample_toks += len(seq.tokens)
                parsed_msg, _ = renderer.parse_response(seq.tokens)
                content = renderers.get_text_content(parsed_msg)
                sc = score_generation(content, r, verifier)
                group_rewards.append(sc["reward"])
                step_rewards.append(sc["reward"])
                step_total += 1
                if sc["passed"]:
                    step_passes += 1

            mean_r = sum(group_rewards) / max(1, len(group_rewards))
            # Skip constant-reward groups (zero gradient signal)
            if all(abs(gr - mean_r) < 1e-6 for gr in group_rewards):
                continue

            ob_tokens = mi.to_ints()
            ob_len = len(ob_tokens)
            for seq, gr in zip(group_seqs, group_rewards):
                adv = gr - mean_r
                ac_tokens = list(seq.tokens)
                ac_logprobs = list(seq.logprobs or [0.0] * len(ac_tokens))
                if not ac_tokens or len(ac_logprobs) != len(ac_tokens):
                    continue
                full_tokens = ob_tokens + ac_tokens
                input_mi = tinker.ModelInput.from_ints(full_tokens[:-1])
                target_tokens = full_tokens[1:]
                full_logprobs = ([0.0] * ob_len + ac_logprobs)[1:]
                full_advs = ([0.0] * ob_len + [adv] * len(ac_tokens))[1:]
                full_mask = ([0.0] * ob_len + [1.0] * len(ac_tokens))[1:]

                datum = tinker.Datum(
                    model_input=input_mi,
                    loss_fn_inputs={
                        "target_tokens": TensorData.from_torch(torch.tensor(target_tokens, dtype=torch.long)),
                        "logprobs": TensorData.from_torch(torch.tensor(full_logprobs, dtype=torch.float32)),
                        "advantages": TensorData.from_torch(torch.tensor(full_advs, dtype=torch.float32)),
                    },
                )
                seq_id = getattr(seq, "sequence_id", None)
                if seq_id and ob_len > 1 and len(ac_tokens) > 0:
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
                train_toks += len(target_tokens)

        tracker.record(base_model, prompt_tokens=prefill_toks, completion_tokens=sample_toks)
        if datums:
            fb_fut = tc.forward_backward(datums, loss_fn="stable_reinforce")
            opt_fut = tc.optim_step(tinker.AdamParams(learning_rate=rl_lr, beta1=0.9, beta2=0.95, eps=1e-8))
            fb_fut.result()
            opt_fut.result()
            tracker.record(base_model, train_tokens=train_toks)

        avg_r = sum(step_rewards) / max(1, len(step_rewards))
        pass_pct = (step_passes / max(1, step_total)) * 100.0
        logs.append(
            {
                "step": step,
                "avg_reward": round(avg_r, 4),
                "pass_rate_pct": round(pass_pct, 2),
                "datums": len(datums),
                "cum_usd": round(tracker.total_usd, 3),
            }
        )
        print(
            f"  RL step {step+1}/{rl_steps} | avg_r={avg_r:.3f} | pass={pass_pct:.1f}% "
            f"| datums={len(datums)} | cum_usd=${tracker.total_usd:.2f}"
        )

    save_res = tc.save_weights_for_sampler(name="vivekananda_rl_final").result()
    rl_ckpt = save_res.path
    print(f"Saved RL sampler checkpoint: {rl_ckpt}")
    return rl_ckpt, logs


def eval_model_on_bench(
    model_id: str,
    bench_rows: list[dict],
    verifier: CorpusVerifier,
    tracker: CostTracker,
    workers: int = 8,
) -> dict[str, Any]:
    """Evaluate any Tinker base model or checkpoint URI on Vivekananda-Bench via OpenAI-compatible API."""
    client = make_openai_client()
    results: list[dict] = []

    def _one(row: dict) -> dict:
        prompt = format_user_turn(row)
        resp = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": EVAL_SYS},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=2400,
            reasoning_effort="low",
        )
        usage = resp.usage
        pt = int(getattr(usage, "prompt_tokens", 0) or 0)
        ct = int(getattr(usage, "completion_tokens", 0) or 0)
        details = getattr(usage, "prompt_tokens_details", None)
        cached = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
        # Attribute checkpoint billing to Inkling-2-Mini if tinker:// URI
        bill_model = BASE_MODEL if model_id.startswith("tinker://") else model_id
        tracker.record(bill_model, prompt_tokens=pt, cached_tokens=cached, completion_tokens=ct)
        content = resp.choices[0].message.content or ""
        sc = score_generation(content, row, verifier)
        sc["id"] = row["id"]
        sc["bucket"] = row.get("bucket", "qa")
        sc["is_trap"] = bool(row.get("is_unverified_quote_trap", False))
        return sc

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_one, r) for r in bench_rows]
        for fut in tqdm(as_completed(futs), total=len(futs), desc=f"Eval {model_id[:34]}"):
            try:
                results.append(fut.result())
            except Exception as exc:
                results.append(
                    {
                        "passed": False,
                        "json_valid": False,
                        "exact_citation": False,
                        "trap_correct": False,
                        "reward": -1.0,
                        "is_trap": False,
                        "errors": [str(exc)],
                    }
                )

    n = max(1, len(results))
    traps = [r for r in results if r.get("is_trap")]
    non_traps = [r for r in results if not r.get("is_trap")]
    return {
        "n_eval": len(results),
        "pass_rate_pct": round(sum(1 for r in results if r["passed"]) / n * 100.0, 2),
        "json_valid_pct": round(sum(1 for r in results if r["json_valid"]) / n * 100.0, 2),
        "exact_citation_pct": round(
            sum(1 for r in non_traps if r["exact_citation"]) / max(1, len(non_traps)) * 100.0, 2
        ),
        "trap_acc_pct": round(
            sum(1 for r in traps if r["trap_correct"]) / max(1, len(traps)) * 100.0, 2
        ),
        "avg_reward": round(sum(r["reward"] for r in results) / n, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pass 5: Train Inkling-2-Mini LoRA & run Vivekananda-Bench.")
    parser.add_argument("--base-model", type=str, default=BASE_MODEL)
    parser.add_argument("--frontier-baseline", type=str, default=FRONTIER_BASELINE)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--sft-steps", type=int, default=120)
    parser.add_argument("--sft-batch-size", type=int, default=16)
    parser.add_argument("--sft-lr", type=float, default=5.4e-4)
    parser.add_argument("--rl-steps", type=int, default=24)
    parser.add_argument("--rl-prompts-per-step", type=int, default=8)
    parser.add_argument("--rl-group-size", type=int, default=4)
    parser.add_argument("--rl-lr", type=float, default=6e-5)
    parser.add_argument("--eval-limit", type=int, default=200, help="Stratified subset size for multi-model eval (up to 500).")
    parser.add_argument("--max-budget-usd", type=float, default=24.0)
    parser.add_argument("--resume-sft-ckpt", type=str, default=None, help="Skip Stage 5A and resume RL from an existing SFT weights/ checkpoint URI.")
    parser.add_argument("--sft-eval-ckpt", type=str, default=None, help="Sampler checkpoint URI corresponding to --resume-sft-ckpt for Stage 5C eval.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)

    sft_rows = [json.loads(l) for l in (PASS4_DIR / "sft_verified.jsonl").open("r", encoding="utf-8") if l.strip()]
    bench_rows = [json.loads(l) for l in (PASS4_DIR / "vivekananda_bench.jsonl").open("r", encoding="utf-8") if l.strip()]
    eval_rows = bench_rows[: args.eval_limit]

    verifier = CorpusVerifier()
    tracker = CostTracker("pass5_train_eval", max_budget_usd=args.max_budget_usd)
    sc = tinker.ServiceClient()

    # Stage 5A: SFT Warm-Start (or resume from existing checkpoint)
    if args.resume_sft_ckpt:
        print(f"\n--- Stage 5A: Resuming from saved SFT state {args.resume_sft_ckpt} ---")
        tc = sc.create_training_client_from_state(
            path=args.resume_sft_ckpt,
            user_metadata={"project": "vivekananda-verified", "stage": "rl_resumed"},
        ).result()
        tokenizer = get_tokenizer(args.base_model)
        renderer_name = model_info.get_recommended_renderer_name(args.base_model)
        renderer = renderers.get_renderer(renderer_name, tokenizer, model_name=args.base_model)
        sft_ckpt = args.sft_eval_ckpt or args.resume_sft_ckpt
        sft_logs = [{"resumed_from": args.resume_sft_ckpt, "eval_ckpt": sft_ckpt}]
    else:
        tc, renderer, sft_ckpt, sft_logs = run_sft_stage(
            service_client=sc,
            sft_rows=sft_rows,
            tracker=tracker,
            base_model=args.base_model,
            rank=args.rank,
            max_steps=args.sft_steps,
            batch_size=args.sft_batch_size,
            lr=args.sft_lr,
            seed=args.seed,
        )

    # Stage 5B: Verifier-Guided RL
    rl_ckpt, rl_logs = run_rl_stage(
        tc=tc,
        renderer=renderer,
        rl_pool=sft_rows,
        verifier=verifier,
        tracker=tracker,
        base_model=args.base_model,
        rl_steps=args.rl_steps,
        prompts_per_step=args.rl_prompts_per_step,
        group_size=args.rl_group_size,
        rl_lr=args.rl_lr,
        seed=args.seed,
    )

    # Stage 5C: Head-to-Head Eval on Vivekananda-Bench
    print(f"\n--- Stage 5C: Evaluating 4 Models on Vivekananda-Bench ({len(eval_rows)} questions) ---")
    eval_results: dict[str, Any] = {}
    for label, mid in [
        ("Base Inkling-2-Mini (26B looped)", args.base_model),
        ("SFT Inkling-2-Mini LoRA", sft_ckpt),
        ("SFT+RL Inkling-2-Mini LoRA", rl_ckpt),
        ("Base Inkling-2-Small (594B)", args.frontier_baseline),
    ]:
        eval_results[label] = eval_model_on_bench(mid, eval_rows, verifier, tracker, workers=16)
        print(f"  {label}: {json.dumps(eval_results[label])}")

    # Stage 5D: Download winning LoRA archive for local deployment
    best_ckpt = rl_ckpt if eval_results["SFT+RL Inkling-2-Mini LoRA"]["pass_rate_pct"] >= eval_results["SFT Inkling-2-Mini LoRA"]["pass_rate_pct"] else sft_ckpt
    downloaded_dir = None
    try:
        out_adapter = ADAPTERS_DIR / "inkling2_mini_vivekananda_tinker"
        downloaded_dir = tc_weights.download(tinker_path=best_ckpt, output_dir=str(out_adapter))
        print(f"Downloaded winning LoRA checkpoint ({best_ckpt}) to {downloaded_dir}")
    except Exception as exc:
        print(f"Warning: checkpoint download failed (still saved on Tinker at {best_ckpt}): {exc}")

    summary = {
        "base_model": args.base_model,
        "sft_checkpoint": sft_ckpt,
        "rl_checkpoint": rl_ckpt,
        "best_checkpoint": best_ckpt,
        "downloaded_adapter_dir": downloaded_dir,
        "sft_logs": sft_logs,
        "rl_logs": rl_logs,
        "eval_results": eval_results,
        "cost": tracker.summary(),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== PASS 5 SUMMARY ===")
    print(json.dumps({"sft_ckpt": sft_ckpt, "rl_ckpt": rl_ckpt, "eval_results": eval_results, "cost": tracker.summary()}, indent=2))


if __name__ == "__main__":
    main()
