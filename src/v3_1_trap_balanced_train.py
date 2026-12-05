"""v3.1 Trap-Balanced 8-Language Indic LoRA (Fixes Affirmative-Citation Prior in v3.0).

Diagnosis from v3.0:
  - v3.0 boosted Script Adherence to 94.06% (#1, beating 594B 91.88%) and Gold Recall to 90.23% (#1, beating 594B 88.28%),
    but because only 57/681 (8.3%) train rows were misattribution traps, Trap Accuracy dropped to 32.81%.

v3.1 Fix:
  - Upsample trap rows 4x and authentic fact-check rows 2x in SFT (62 steps, gentler lr=3.5e-4).
  - Guarantee 2 trap + 2 authentic fact-check + 4 noisy-retrieval Q&A rows in EVERY 8-language StableReinforce RL step (24 steps).
  - Export downloadable PEFT weights (`vivekananda_v3_1_indic_rl_external`) + evaluate on Vivekananda-Bench-Indic (N=320)
    and merge cleanly into data/passes/v3_indic/summary.json alongside Base Mini, v2.1 English, v3.0, and 594B Small.
"""

from __future__ import annotations

import json
import math
import random
import time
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

from tinker_client import CostTracker
from v3_build_indic_dataset import INDIC_LANGUAGES
from v3_train_eval_indic import (
    ADAPTERS_DIR,
    BASE_MODEL,
    V3_DIR,
    eval_indic_model,
    format_indic_prompt,
    format_indic_target,
    patch_adapter_config,
    score_indic_row,
)
from verifier import CorpusVerifier

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def main() -> None:
    t0 = time.time()
    seed = 2027
    sft_steps = 62
    sft_bs = 16
    sft_lr = 3.5e-4
    rl_steps = 24
    rl_group_size = 4
    rl_lr = 5.5e-5

    train_rows = [json.loads(l) for l in (V3_DIR / "indic_sft_verified.jsonl").open(encoding="utf-8") if l.strip()]
    bench_rows = [json.loads(l) for l in (V3_DIR / "benchmark_indic.jsonl").open(encoding="utf-8") if l.strip()]

    # Build trap-balanced SFT pool: 4x traps, 2x authentic fact-checks, 1x Q&A
    traps = [r for r in train_rows if r.get("is_unverified_quote_trap")]
    auth_fc = [r for r in train_rows if r.get("task_type") == "fact_check_indic" and not r.get("is_unverified_quote_trap")]
    qas = [r for r in train_rows if r.get("task_type") != "fact_check_indic"]
    balanced_pool = qas + auth_fc * 2 + traps * 4
    print(
        f"v3.1 Trap-Balanced SFT pool: total={len(balanced_pool)} "
        f"(qa={len(qas)}, auth_fc={len(auth_fc)*2}, traps={len(traps)*4} [{len(traps)*4/len(balanced_pool)*100:.1f}%])"
    )

    verifier = CorpusVerifier()
    tracker = CostTracker("v3_1_indic_balanced", max_budget_usd=10.0)
    sc = tinker.ServiceClient()

    tc = sc.create_lora_training_client(
        base_model=BASE_MODEL,
        rank=32,
        seed=seed,
        user_metadata={"project": "vivekananda-v3_1-indic", "stage": "trap-balanced-sft+rl", "languages": "8-indic"},
    ).result()
    tokenizer = get_tokenizer(BASE_MODEL)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(BASE_MODEL), tokenizer, model_name=BASE_MODEL)

    rng = random.Random(seed)
    order = list(balanced_pool)
    rng.shuffle(order)
    while len(order) < sft_steps * sft_bs:
        extra = list(balanced_pool)
        rng.shuffle(extra)
        order.extend(extra)

    print(f"\n=== Stage v3.1-A: Trap-Balanced 8-Language SFT ({sft_steps} steps, bs={sft_bs}, lr={sft_lr}) ===")
    sft_logs: list[dict] = []
    for step in range(sft_steps):
        tracker.check_budget()
        batch = order[step * sft_bs : (step + 1) * sft_bs]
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

        warmup = max(2, int(sft_steps * 0.08))
        if step < warmup:
            cur_lr = sft_lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, sft_steps - warmup)
            cur_lr = sft_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

        fb_fut = tc.forward_backward(datums, loss_fn="cross_entropy")
        opt_fut = tc.optim_step(tinker.AdamParams(learning_rate=cur_lr, beta1=0.9, beta2=0.95, eps=1e-8))
        fb_res = fb_fut.result()
        opt_fut.result()

        nll = float(compute_mean_nll([o["logprobs"] for o in fb_res.loss_fn_outputs], [d.loss_fn_inputs["weights"] for d in datums]))
        tracker.record(BASE_MODEL, train_tokens=step_toks)
        sft_logs.append({"step": step, "nll": round(nll, 4), "tokens": step_toks})
        if step % 10 == 0 or step == sft_steps - 1:
            print(f"  v3.1 SFT {step+1}/{sft_steps} | nll={nll:.4f} | lr={cur_lr:.2e} | cum_usd=${tracker.total_usd:.2f}")

    tc.save_state(name="vivekananda_v3_1_indic_sft_state").result()
    sft_ckpt = tc.save_weights_for_sampler(name="vivekananda_v3_1_indic_sft_final").result().path
    print(f"Saved v3.1 SFT sampler: {sft_ckpt}")

    # === Stage v3.1-B: Trap-Guaranteed 8-Language StableReinforce RL ===
    print(f"\n=== Stage v3.1-B: Trap-Guaranteed 8-Language StableReinforce RL ({rl_steps} steps, G={rl_group_size}) ===")
    lang_order = list(INDIC_LANGUAGES.keys())
    qa_by_lang = {c: [r for r in qas if r["lang"] == c] for c in lang_order}
    af_by_lang = {c: [r for r in auth_fc if r["lang"] == c] for c in lang_order}
    tr_by_lang = {c: [r for r in traps if r["lang"] == c] for c in lang_order}
    for d in (qa_by_lang, af_by_lang, tr_by_lang):
        for c in d:
            rng.shuffle(d[c])

    stop_seqs = renderer.get_stop_sequences()
    sp = tinker.SamplingParams(max_tokens=1600, temperature=0.75, stop=stop_seqs)
    rl_logs: list[dict] = []

    for step in range(rl_steps):
        tracker.check_budget()
        # Rotate language assignments: every step has 1 prompt from EACH of the 8 languages:
        # 2 traps + 2 authentic fact-checks + 4 noisy-retrieval Q&As!
        rotated = lang_order[step % 8 :] + lang_order[: step % 8]
        batch = []
        for idx_l, c in enumerate(rotated):
            if idx_l < 2 and tr_by_lang[c]:
                batch.append(tr_by_lang[c][(step + idx_l) % len(tr_by_lang[c])])
            elif idx_l < 4 and af_by_lang[c]:
                batch.append(af_by_lang[c][(step + idx_l) % len(af_by_lang[c])])
            else:
                batch.append(qa_by_lang[c][(step + idx_l) % len(qa_by_lang[c])])

        sampler = tc.save_weights_and_get_sampling_client(record_stability_info=True).result()
        prompt_inputs: list[tinker.ModelInput] = []
        futs = []
        for r in batch:
            sys_p, usr_p = format_indic_prompt(r)
            mi = renderer.build_generation_prompt([{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}])
            prompt_inputs.append(mi)
            futs.append(sampler.sample(prompt=mi, num_samples=rl_group_size, sampling_params=sp))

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
            opt_f = tc.optim_step(tinker.AdamParams(learning_rate=rl_lr, beta1=0.9, beta2=0.95, eps=1e-8))
            fb_f.result()
            opt_f.result()
            tracker.record(BASE_MODEL, train_tokens=t_toks)

        avg_r = sum(step_r) / max(1, len(step_r))
        pass_pct = step_pass / max(1, step_tot) * 100.0
        rl_logs.append({"step": step, "avg_r": round(avg_r, 4), "pass_pct": round(pass_pct, 2), "datums": len(datums)})
        print(f"  v3.1 RL {step+1}/{rl_steps} | avg_r={avg_r:.3f} | pass={pass_pct:.1f}% | datums={len(datums)} | cum_usd=${tracker.total_usd:.2f}")

    rl_ckpt = tc.save_weights_for_sampler(name="vivekananda_v3_1_indic_rl_final").result().path
    ext_ckpt = tc.save_weights_external(name="vivekananda_v3_1_indic_rl_external").result().path
    print(f"Saved v3.1 RL sampler: {rl_ckpt}")
    print(f"Saved v3.1 external weights: {ext_ckpt}")

    # Download & patch adapter_config.json
    raw_dl = ADAPTERS_DIR / "tinker_archive_v3_1_indic"
    downloaded_dir = tc_weights.download(tinker_path=ext_ckpt, output_dir=str(raw_dl))
    patch_adapter_config(raw_dl)
    print(f"Downloaded & patched v3.1 PEFT archive -> {downloaded_dir}")

    # Evaluate ONLY v3.1 on Vivekananda-Bench-Indic (N=320), preserving existing 4 models in summary.json!
    print(f"\n=== Evaluating v3.1 Trap-Balanced Indic LoRA on Vivekananda-Bench-Indic (N={len(bench_rows)}) ===")
    v3_1_eval = eval_indic_model(rl_ckpt, bench_rows, verifier, tracker, workers=16)
    print(f"  [v3.1 Indic SFT+RL LoRA (26B)] OVERALL: {json.dumps(v3_1_eval['overall'])}")

    prev = json.loads((V3_DIR / "summary.json").read_text(encoding="utf-8"))
    prev["v3_1"] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "sft_checkpoint": sft_ckpt,
        "rl_checkpoint": rl_ckpt,
        "external_checkpoint": ext_ckpt,
        "downloaded_dir": downloaded_dir,
        "sft_logs": sft_logs,
        "rl_logs": rl_logs,
        "cost": tracker.summary(),
    }
    # Insert v3.1 right after v3.0 in eval_results so the 5-model table tells the complete ablation story!
    new_evals: dict[str, Any] = {}
    for k, v in prev["eval_results"].items():
        if k == "v3.0 Indic SFT+RL LoRA (26B)":
            new_evals["v3.0 Indic LoRA — Unbalanced (26B)"] = v
            new_evals["v3.1 Indic LoRA — Trap-Balanced (26B)"] = v3_1_eval
        else:
            new_evals[k] = v
    prev["eval_results"] = new_evals
    prev["rl_checkpoint"] = rl_ckpt
    prev["external_checkpoint"] = ext_ckpt
    prev["downloaded_dir"] = downloaded_dir
    (V3_DIR / "summary.json").write_text(json.dumps(prev, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 5-MODEL VIVEKANANDA-BENCH-INDIC ABLATION SUMMARY ===")
    for label, res in new_evals.items():
        print(f"  {label:40s}: {res['overall']}")
    print("v3.1 Cost:", json.dumps(tracker.summary(), indent=2))


if __name__ == "__main__":
    main()
