---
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
| `corpus` | 17,396 | Canonical paragraph-level corpus across all 9 volumes (1,289 docs, 1,468,734 words, 0 leftover wiki templates) |
| `sft_verified` | 2,526 | 100% verbatim-verified scholarly Q&A, cross-volume synthesis, Sanskrit/epistolary grounding & quote fact-checks (zero overlap with benchmarks) |
| `dpo_pairs` | 1,172 | High-contrast `(chosen, rejected)` preference pairs mined from deterministic citation failures + cross-model rubric judging |
| `benchmark` | 500 | Held-out `Vivekananda-Bench` (Mode 1: Oracle Open-Book) |
| `benchmark_noisy_retrieval` | 500 | Held-out `Vivekananda-Bench` (Mode 2: 10-Distractor Hard Noisy Retrieval) |
| `benchmark_closed_book` | 500 | Held-out `Vivekananda-Bench` (Mode 3: Zero-Context Closed-Book Recall & Anti-Hallucination) |

### `sft_verified` Bucket Breakdown
```json
{
  "fact_check": 132,
  "concept_epistle": 455,
  "cross_volume": 550,
  "qa": 1389
}
```

---

## `Vivekananda-Bench` v2.0 Leaderboards

### Mode 1 — Oracle Open-Book (N = 500)
| Model | Verifier Pass Rate | Exact Citation Rate | Fake-Quote Trap Acc | Avg Reward |
| :--- | :---: | :---: | :---: | :---: |
| `Base Inkling-2-Mini (26B looped)` | 97.0% | 96.7% | 100.0% | 1.1675 |
| `SFT Inkling-2-Mini LoRA` | 96.4% | 96.2% | 100.0% | 1.1899 |
| `SFT+RL Inkling-2-Mini LoRA` | 97.6% | 97.6% | 98.0% | 1.2125 |
| `Base Inkling-2-Small (594B)` | 97.8% | 97.6% | 100.0% | 1.2285 |

### Mode 2 — Hard Noisy-Retrieval (10 Cross-Document FTS5 Distractors, N = 250)
| Model | Strict Pass (Gold + Distractor-Free) | Gold Recall | Distractor-Free | Fake-Quote Trap Acc | Avg Reward |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Base Inkling-2-Mini (26B looped)` | **78.8%** | 96.5% | 79.6% | 100.0% | 1.0826 |
| `v2 SFT+RL Inkling-2-Mini LoRA` | **75.6%** | 97.5% | 78.0% | 96.0% | 1.0810 |
| `Base Inkling-2-Small (594B)` | **73.6%** | 99.0% | 73.6% | 100.0% | 1.0592 |
| `v2.1 SFT+RL Inkling-2-Mini LoRA` | **74.0%** | 97.0% | 77.6% | 94.0% | 1.0458 |

### Mode 3 — Closed-Book Zero-Context Recall & Anti-Hallucination (N = 250)
| Model | Strict Pass | Zero Fabricated Quotes | Fake-Quote Trap Acc | Volume Recall | Avg Reward |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Base Inkling-2-Mini (26B looped)` | **93.2%** | 97.2% | 94.0% | 19.0% | 0.7484 |
| `v2 SFT+RL Inkling-2-Mini LoRA` | **17.6%** | 17.6% | 18.0% | 30.0% | -0.6276 |
| `Base Inkling-2-Small (594B)` | **92.4%** | 98.8% | 94.0% | 52.5% | 0.8720 |
| `v2.1 SFT+RL Inkling-2-Mini LoRA` | **88.0%** | 89.6% | 70.0% | 29.0% | 0.6928 |

---

## Licensing
- **Source Corpus (`corpus`):** Public Domain (English Wikisource edition of *The Complete Works of Swami Vivekananda*).
- **Annotations, Splits, Benchmarks, Verifier & Trained LoRA Adapters:** Apache 2.0.
