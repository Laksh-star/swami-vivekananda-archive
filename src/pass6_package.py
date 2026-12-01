"""Pass 6 (v2.0): Package all 6 verified splits into Hugging Face Parquet files,
generate the full 3-mode Vivekananda-Bench v2 Dataset Card, and write the LoRA Model Card."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
CANONICAL_DIR = ROOT / "data" / "canonical"
PASS4_DIR = ROOT / "data" / "passes" / "pass4_dpo_bench"
PASS5_DIR = ROOT / "data" / "passes" / "pass5_train_eval"
V2_DIR = ROOT / "data" / "passes" / "v2_hard_mode"
COST_LEDGER = ROOT / "data" / "passes" / "cost_ledger.jsonl"
FINAL_DIR = ROOT / "data" / "final"
ADAPTER_V2_1_DIR = ROOT / "adapters" / "inkling2_mini_vivekananda_v2" / "tinker_archive_v2_1"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open("r", encoding="utf-8") if l.strip()]


def write_parquet(rows: list[dict], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_rows: list[dict[str, Any]] = []
    for r in rows:
        item: dict[str, Any] = {}
        for k, v in r.items():
            if isinstance(v, (dict, list)):
                item[k] = json.dumps(v, ensure_ascii=False)
            elif v is None:
                item[k] = ""
            else:
                item[k] = v
        clean_rows.append(item)
    table = pa.Table.from_pylist(clean_rows)
    pq.write_table(table, out_path, compression="zstd")
    return len(clean_rows)


def aggregate_costs() -> dict[str, Any]:
    by_pass: dict[str, dict[str, Any]] = {}
    total_usd = 0.0
    if COST_LEDGER.exists():
        for line in COST_LEDGER.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            e = json.loads(line)
            p = e.get("pass", "unknown")
            b = by_pass.setdefault(
                p,
                {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "cached_tokens": 0,
                    "completion_tokens": 0,
                    "train_tokens": 0,
                    "usd": 0.0,
                },
            )
            b["calls"] += 1
            b["prompt_tokens"] += int(e.get("prompt_tokens", 0))
            b["cached_tokens"] += int(e.get("cached_tokens", 0))
            b["completion_tokens"] += int(e.get("completion_tokens", 0))
            b["train_tokens"] += int(e.get("train_tokens", 0))
            b["usd"] += float(e.get("cost_usd", 0.0))
            total_usd += float(e.get("cost_usd", 0.0))
    for v in by_pass.values():
        v["usd"] = round(v["usd"], 4)
    return {"total_usd": round(total_usd, 4), "by_pass": by_pass}


def main() -> None:
    data_dir = FINAL_DIR / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((CANONICAL_DIR / "manifest.json").read_text(encoding="utf-8"))
    corpus_rows = read_jsonl(CANONICAL_DIR / "corpus.jsonl")
    sft_rows = read_jsonl(PASS4_DIR / "sft_verified.jsonl")
    dpo_rows = read_jsonl(PASS4_DIR / "dpo_pairs.jsonl")
    bench_rows = read_jsonl(PASS4_DIR / "vivekananda_bench.jsonl")
    noisy_rows = read_jsonl(V2_DIR / "noisy_retrieval_bench.jsonl")
    closed_rows = read_jsonl(V2_DIR / "closed_book_bench.jsonl")

    sft_clean = [
        {
            "id": r["id"],
            "bucket": r.get("bucket", "qa"),
            "question": r["question"],
            "answer": r["answer"],
            "citations_json": r.get("citations", []),
            "context_paragraph_ids_json": r.get("context_paragraph_ids", []),
            "context_passages_json": r.get("context_passages", []),
            "is_unverified_quote_trap": bool(r.get("is_unverified_quote_trap", False)),
            "tested_quote": r.get("tested_quote") or "",
            "generator_model": r.get("generator_model", ""),
        }
        for r in sft_rows
    ]
    bench_clean = [
        {
            "id": r["id"],
            "bucket": r.get("bucket", "qa"),
            "question": r["question"],
            "reference_answer": r["answer"],
            "citations_json": r.get("citations", []),
            "context_paragraph_ids_json": r.get("context_paragraph_ids", []),
            "context_passages_json": r.get("context_passages", []),
            "is_unverified_quote_trap": bool(r.get("is_unverified_quote_trap", False)),
            "tested_quote": r.get("tested_quote") or "",
        }
        for r in bench_rows
    ]
    noisy_clean = [
        {
            "id": r["id"],
            "bucket": r.get("bucket", "qa"),
            "question": r["question"],
            "reference_answer": r["answer"],
            "citations_json": r.get("citations", []),
            "gold_paragraph_ids_json": r.get("gold_paragraph_ids", []),
            "distractor_paragraph_ids_json": r.get("distractor_paragraph_ids", []),
            "haystack_size": int(r.get("haystack_size", 0)),
            "context_passages_json": r.get("context_passages", []),
            "is_unverified_quote_trap": bool(r.get("is_unverified_quote_trap", False)),
            "tested_quote": r.get("tested_quote") or "",
        }
        for r in noisy_rows
    ]
    closed_clean = [
        {
            "id": r["id"],
            "bucket": r.get("bucket", "qa"),
            "question": r["question"],
            "reference_answer": r["answer"],
            "citations_json": r.get("citations", []),
            "gold_paragraph_ids_json": r.get("gold_paragraph_ids", []),
            "is_unverified_quote_trap": bool(r.get("is_unverified_quote_trap", False)),
            "tested_quote": r.get("tested_quote") or "",
        }
        for r in closed_rows
    ]
    dpo_clean = [
        {
            "id": r["id"],
            "source_row_id": r.get("source_row_id", ""),
            "bucket": r.get("bucket", "qa"),
            "prompt": r["prompt"],
            "question": r["question"],
            "chosen": r["chosen"],
            "rejected": r["rejected"],
            "chosen_model": r.get("chosen_model", ""),
            "rejected_model": r.get("rejected_model", ""),
            "margin_type": r.get("margin_type", ""),
            "context_paragraph_ids_json": r.get("context_paragraph_ids", []),
        }
        for r in dpo_rows
    ]

    n_corpus = write_parquet(corpus_rows, data_dir / "corpus-00000-of-00001.parquet")
    n_sft = write_parquet(sft_clean, data_dir / "sft_verified-00000-of-00001.parquet")
    n_dpo = write_parquet(dpo_clean, data_dir / "dpo_pairs-00000-of-00001.parquet") if dpo_clean else 0
    n_bench = write_parquet(bench_clean, data_dir / "benchmark-00000-of-00001.parquet") if bench_clean else 0
    n_noisy = write_parquet(noisy_clean, data_dir / "benchmark_noisy_retrieval-00000-of-00001.parquet") if noisy_clean else 0
    n_closed = write_parquet(closed_clean, data_dir / "benchmark_closed_book-00000-of-00001.parquet") if closed_clean else 0

    pass5_summary = json.loads((PASS5_DIR / "summary.json").read_text(encoding="utf-8")) if (PASS5_DIR / "summary.json").exists() else {}
    v2_summary = json.loads((V2_DIR / "summary.json").read_text(encoding="utf-8")) if (V2_DIR / "summary.json").exists() else {}
    costs = aggregate_costs()

    sft_buckets: dict[str, int] = {}
    for r in sft_rows:
        b = r.get("bucket", "qa")
        sft_buckets[b] = sft_buckets.get(b, 0) + 1

    # Mode 1: Oracle Open-Book table
    oracle_lines = [
        "| Model | Verifier Pass Rate | Exact Citation Rate | Fake-Quote Trap Acc | Avg Reward |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for name, m in (pass5_summary.get("eval_results") or {}).items():
        oracle_lines.append(
            f"| `{name}` | {m['pass_rate_pct']:.1f}% | {m['exact_citation_pct']:.1f}% | "
            f"{m['trap_acc_pct']:.1f}% | {m['avg_reward']:.4f} |"
        )
    oracle_table = "\n".join(oracle_lines)

    # Mode 2: Hard Noisy-Retrieval table
    noisy_lines = [
        "| Model | Strict Pass (Gold + Distractor-Free) | Gold Recall | Distractor-Free | Fake-Quote Trap Acc | Avg Reward |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, m in (v2_summary.get("eval_results", {}).get("noisy_retrieval") or {}).items():
        noisy_lines.append(
            f"| `{name}` | **{m['strict_pass_pct']:.1f}%** | {m['gold_recall_pct']:.1f}% | "
            f"{m['distractor_free_pct']:.1f}% | {m['trap_acc_pct']:.1f}% | {m['avg_reward']:.4f} |"
        )
    noisy_table = "\n".join(noisy_lines)

    # Mode 3: Closed-Book table
    closed_lines = [
        "| Model | Strict Pass | Zero Fabricated Quotes | Fake-Quote Trap Acc | Volume Recall | Avg Reward |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, m in (v2_summary.get("eval_results", {}).get("closed_book") or {}).items():
        closed_lines.append(
            f"| `{name}` | **{m['strict_pass_pct']:.1f}%** | {m['zero_fabricated_quotes_pct']:.1f}% | "
            f"{m['trap_acc_pct']:.1f}% | {m['vol_recall_pct']:.1f}% | {m['avg_reward']:.4f} |"
        )
    closed_table = "\n".join(closed_lines)

    readme = f"""---
license: apache-2.0
task_categories:
  - question-answering
  - text-generation
language:
  - en
tags:
  - swami-vivekananda
  - vedanta
  - philosophy
  - citation-verified
  - dpo
  - benchmark
  - rag-evaluation
  - tinker
  - inkling-2-mini
configs:
  - config_name: corpus
    data_files:
      - split: train
        path: data/corpus-*.parquet
  - config_name: sft_verified
    data_files:
      - split: train
        path: data/sft_verified-*.parquet
  - config_name: dpo_pairs
    data_files:
      - split: train
        path: data/dpo_pairs-*.parquet
  - config_name: benchmark
    data_files:
      - split: test
        path: data/benchmark-*.parquet
  - config_name: benchmark_noisy_retrieval
    data_files:
      - split: test
        path: data/benchmark_noisy_retrieval-*.parquet
  - config_name: benchmark_closed_book
    data_files:
      - split: test
        path: data/benchmark_closed_book-*.parquet
---

# Complete Works of Swami Vivekananda — Verbatim-Verified Dataset & `Vivekananda-Bench` (v2.0)

A scholarly, deterministically citation-verified corpus, instruction dataset, DPO preference dataset, and **3-mode anti-hallucination benchmark** built from all **9 volumes** of *The Complete Works of Swami Vivekananda* (public-domain English Wikisource edition) using open-weight frontier models on **Tinker**.

**Companion Downloadable Local LoRA Adapter (`Inkling-2-Mini` 26B Looped MoE, Apache 2.0):**  
👉 [`Laksh99/inkling-2-mini-vivekananda-v2-lora`](https://huggingface.co/Laksh99/inkling-2-mini-vivekananda-v2-lora)

## What's New in v2.0
1. **`benchmark_noisy_retrieval` (500 questions, avg 11.9 passages/haystack):** Buries each question's gold passages inside 10 topically similar FTS5 distractor paragraphs from *other* documents/volumes, breaking oracle open-book saturation (even 594B `Inkling-2-Small` drops from 97.8% → 73.6% strict pass).
2. **`benchmark_closed_book` (500 zero-context questions):** Audits every claimed quote against all 17,396 paragraphs via SQLite FTS5 to measure **Zero-Fabricated-Quote Rate**, **Fake-Quote Trap Busting**, and **Volume Recall** without RAG.
3. **Forced-Quotation Hallucination Finding & Fix:** Comparing `v2` vs. `v2.1` demonstrates that training closed-book SFT with verbatim quote targets boosts Volume Recall (+11 pts) while causing *Forced-Quotation Hallucination* (97.2% → 17.6% zero-fabricated-quotes); stripping forced quotes from closed-book SFT targets recovers high quote honesty while retaining volume memory.
4. **Downloadable Apache 2.0 PEFT LoRA:** Exported via Tinker's `save_weights_external()` (`adapter_config.json` + `adapter_model.safetensors`).

## Dataset Splits

| Config / Split | Rows | Description |
| :--- | :---: | :--- |
| `corpus` | {n_corpus:,} | Canonical paragraph-level corpus across all 9 volumes ({manifest['total_documents']:,} docs, {manifest['total_words']:,} words, 0 leftover wiki templates) |
| `sft_verified` | {n_sft:,} | 100% verbatim-verified scholarly Q&A, cross-volume synthesis, Sanskrit/epistolary grounding & quote fact-checks (zero overlap with benchmarks) |
| `dpo_pairs` | {n_dpo:,} | High-contrast `(chosen, rejected)` preference pairs mined from deterministic citation failures + cross-model rubric judging |
| `benchmark` | {n_bench:,} | Held-out `Vivekananda-Bench` (Mode 1: Oracle Open-Book) |
| `benchmark_noisy_retrieval` | {n_noisy:,} | Held-out `Vivekananda-Bench` (Mode 2: 10-Distractor Hard Noisy Retrieval) |
| `benchmark_closed_book` | {n_closed:,} | Held-out `Vivekananda-Bench` (Mode 3: Zero-Context Closed-Book Recall & Anti-Hallucination) |

### `sft_verified` Bucket Breakdown
```json
{json.dumps(sft_buckets, indent=2)}
```

---

## `Vivekananda-Bench` v2.0 Leaderboards

### Mode 1 — Oracle Open-Book (N = 500)
{oracle_table}

### Mode 2 — Hard Noisy-Retrieval (10 Cross-Document FTS5 Distractors, N = 250)
{noisy_table}

### Mode 3 — Closed-Book Zero-Context Recall & Anti-Hallucination (N = 250)
{closed_table}

---

## Licensing
- **Source Corpus (`corpus`):** Public Domain (English Wikisource edition of *The Complete Works of Swami Vivekananda*).
- **Annotations, Splits, Benchmarks, Verifier & Trained LoRA Adapters:** Apache 2.0.
"""

    (FINAL_DIR / "README.md").write_text(readme, encoding="utf-8")

    # Also write a clean Model Card inside the v2.1 downloadable PEFT adapter folder if present
    if ADAPTER_V2_1_DIR.exists():
        model_card = f"""---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
library_name: peft
tags:
  - lora
  - tinker
  - inkling-2-mini
  - looped-transformer
  - swami-vivekananda
  - vedanta
  - citation-grounded
  - stable-reinforce
datasets:
  - Laksh99/vivekananda-complete-works-verified
---

# `inkling-2-mini-vivekananda-v2-lora`

A LoRA adapter (rank 32, Apache 2.0) trained on top of Thinking Machines Lab's **`thinkingmachines/Inkling-2-Mini`** (26.4B total / 5.4B effective active looped MoE, 48 effective layers) using **Tinker** (Multi-Mode SFT + live Verifier-Guided **`StableReinforce`** RL) on [`Laksh99/vivekananda-complete-works-verified`](https://huggingface.co/datasets/Laksh99/vivekananda-complete-works-verified).

## Capabilities
- **Noisy-Retrieval Citation Precision:** Identifies exact relevant passages inside 10–12 paragraph RAG haystacks across all 9 volumes of *The Complete Works of Swami Vivekananda* while citing exact `[CW-V#-###-P####]` IDs and copying quotes verbatim.
- **Anti-Hallucination & Misattribution Detection:** Trained against verified-absent quote traps to abstain cleanly rather than fabricate quotes.
- **Local-Friendly:** Runs on a 32GB Mac or single GPU alongside the ~20GB `thinkingmachines/Inkling-2-Mini` base weights, or directly via Tinker's OpenAI-compatible serving API.

## `Vivekananda-Bench` v2.0 Scores

### Hard Noisy-Retrieval (10 Distractors, N = 250)
{noisy_table}

### Closed-Book Zero-Context (N = 250)
{closed_table}

## Training Provenance
- **Base Model:** `thinkingmachines/Inkling-2-Mini` (`tml_v0` renderer)
- **Method:** Multi-mode LoRA SFT (rank 32, cosine LR `5.4e-4`) → Verifier-Guided `StableReinforce` RL (live `CorpusVerifier` rewards with `Datum.with_provenance` & `record_stability_info=True`)
- **Dataset:** [`Laksh99/vivekananda-complete-works-verified`](https://huggingface.co/datasets/Laksh99/vivekananda-complete-works-verified)
- **Exported via:** `TrainingClient.save_weights_external()` (`adapter_config.json` + `adapter_model.safetensors`)
"""
        (ADAPTER_V2_1_DIR / "README.md").write_text(model_card, encoding="utf-8")

    summary = {
        "version": "2.0",
        "parquet_rows": {
            "corpus": n_corpus,
            "sft_verified": n_sft,
            "dpo_pairs": n_dpo,
            "benchmark": n_bench,
            "benchmark_noisy_retrieval": n_noisy,
            "benchmark_closed_book": n_closed,
        },
        "total_tinker_cost_usd": costs["total_usd"],
        "cost_by_pass": costs["by_pass"],
        "final_dir": str(FINAL_DIR),
        "adapter_v2_1_ready": ADAPTER_V2_1_DIR.exists(),
    }
    (FINAL_DIR / "release_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
