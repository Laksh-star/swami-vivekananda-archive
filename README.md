# Verified Vivekananda — Dataset Pipeline, `Vivekananda-Bench`, `Inkling-2-Mini` LoRA & Study App

End-to-end **Tinker** data engineering, reinforcement learning, evaluation, and web application built from all **9 public-domain volumes** of *The Complete Works of Swami Vivekananda* (1,289 documents · 17,396 canonical paragraphs · 1,468,734 words).

## Live Published Assets (Hugging Face Hub)

| Asset | Repository | Version / License |
| :--- | :--- | :--- |
| **6-Split Verbatim-Verified Dataset & Benchmark** | [Laksh99/vivekananda-complete-works-verified](https://huggingface.co/datasets/Laksh99/vivekananda-complete-works-verified) | `v1.0`, `v2.0` · Public Domain (`corpus`) / Apache 2.0 |
| **Downloadable Local PEFT LoRA (`Inkling-2-Mini` 26B Looped MoE)** | [Laksh99/inkling-2-mini-vivekananda-v2-lora](https://huggingface.co/Laksh99/inkling-2-mini-vivekananda-v2-lora) | `v2.0` · 1.48 GB Safetensors · Apache 2.0 |

![Hugging Face Dataset Viewer for Laksh99/vivekananda-complete-works-verified](docs/screenshots/01_hf_dataset_v2.png)

---

## What's Inside This Repository

1. **Verified Vivekananda — Study App & Quote Fact-Checker (`app/`)**
   - FastAPI + SQLite FTS5 + editorial parchment web UI (`http://127.0.0.1:8787`) featuring:
     - **Quote Fact-Checker:** Millisecond exact-substring verification against all 17,396 paragraphs + closest authentic passages + optional Tinker v2.1 LoRA comparison.
     - **Cross-Volume Scholar Q&A:** 10-passage cross-volume retrieval → live Tinker LoRA / 594B synthesis → deterministic `CorpusVerifier` badge + clickable `[CW-...]` Source Passage Drawer.
     - **9-Volume & Sanskrit Explorer:** Browse 15 thematic clusters, 317 multi-document Sanskrit/Vedanta terms, and full-text corpus search.
     - **Built-in User Guide & Help tab** inside the app.
2. **Deterministic Verifier & Corpus Pipeline (`src/`)**
   - Resumable, budget-capped scripts covering Wikisource batch ingestion (`Pass 0`), free-tier smoke testing (`Pass 1`), full-corpus concept graph indexing (`Pass 2`), multi-model verified generation (`Pass 3`), DPO preference mining & benchmark splitting (`Pass 4`), Tinker SFT + `StableReinforce` RL + `save_weights_external()` PEFT export (`Pass 5` & `v2 Hard Mode`), Parquet packaging (`Pass 6`), and Hugging Face Hub publishing.
3. **Documentation**
   - [ARCHITECTURE.md](ARCHITECTURE.md) — Full pipeline & runtime architecture, schemas, verifier math, and Tinker SDK v0.41 RL contracts.
   - [USER_GUIDE.md](USER_GUIDE.md) — Step-by-step guide for the Study App, Quote Fact-Checker, Python dataset usage, and local LoRA deployment.
   - [FIELD_NOTES.md](FIELD_NOTES.md) — Detailed build log, field gotchas caught & fixed, screenshots, and full cost audit.

---

## `Vivekananda-Bench` v2.0 Highlights

### Mode 1 — Oracle Open-Book (N = 500)
| Model | Verifier Pass Rate | Exact Citation Rate | Fake-Quote Trap Acc | Avg Reward |
| :--- | :---: | :---: | :---: | :---: |
| Base `Inkling-2-Mini` (26B looped) | 97.0% | 96.67% | 100.0% | 1.1675 |
| v1 SFT `Inkling-2-Mini` LoRA | 96.4% | 96.22% | 100.0% | 1.1899 |
| **v1 SFT+RL `Inkling-2-Mini` LoRA (`StableReinforce`)** | **97.6%** | **97.56%** | 98.0% | **1.2125** |
| Base `Inkling-2-Small` (594B MoE) | 97.8% | **97.56%** | 100.0% | 1.2285 |

### Mode 2 — Hard Noisy-Retrieval (10 Cross-Document FTS5 Distractors, N = 250)
| Model | Strict Pass (Gold + Distractor-Free) | Gold Recall | Distractor-Free | Fake-Quote Trap Acc | Avg Reward |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base `Inkling-2-Mini` (26B looped) | **78.8%** | 96.5% | **79.6%** | 100.0% | **1.0826** |
| v2 SFT+RL `Inkling-2-Mini` LoRA | 75.6% | **97.5%** | 78.0% | 96.0% | 1.0810 |
| v2.1 SFT+RL `Inkling-2-Mini` LoRA | 74.0% | 97.0% | 77.6% | 94.0% | 1.0458 |
| Base `Inkling-2-Small` (594B MoE) | 73.6% | 99.0% | 73.6% | 100.0% | 1.0592 |

### Mode 3 — Closed-Book Zero-Context Recall & Anti-Hallucination (N = 250)
| Model | Strict Pass | Zero Fabricated Quotes | Fake-Quote Trap Acc | Volume Recall | Avg Reward |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base `Inkling-2-Mini` (26B looped) | **93.2%** | 97.2% | 94.0% | 19.0% | 0.7484 |
| v2 SFT+RL LoRA *(forced-quote ablation)* | 17.6% | 17.6% | 18.0% | **30.0%** | -0.6276 |
| **v2.1 SFT+RL LoRA *(fixed — published)*** | **88.0%** | **89.6%** | 70.0% | **29.0%** | 0.6928 |
| Base `Inkling-2-Small` (594B MoE) | 92.4% | **98.8%** | 94.0% | **52.5%** | **0.8720** |

---

## Quick Start

### 1. Environment Setup
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e . fastapi uvicorn
cp .env.example .env
# Add TINKER_API_KEY (and optional HF_TOKEN) to .env
```

### 2. Rebuild Local Corpus & SQLite Verifier DB (or pull directly from Hugging Face)
```bash
.venv/bin/python src/fetch_wikisource.py --batch-size 50
.venv/bin/python src/build_corpus.py
.venv/bin/python src/verifier.py
```

### 3. Run the Verified Vivekananda Study App & Quote Fact-Checker
```bash
.venv/bin/uvicorn server:app --app-dir app --host 127.0.0.1 --port 8787
# Open http://127.0.0.1:8787
```

### 4. Load the Published Dataset in Python
```python
from datasets import load_dataset

corpus = load_dataset("Laksh99/vivekananda-complete-works-verified", "corpus", split="train")
sft    = load_dataset("Laksh99/vivekananda-complete-works-verified", "sft_verified", split="train")
dpo    = load_dataset("Laksh99/vivekananda-complete-works-verified", "dpo_pairs", split="train")
noisy  = load_dataset("Laksh99/vivekananda-complete-works-verified", "benchmark_noisy_retrieval", split="test")
```

---

## Repository Structure

```text
vivekananda-tinker-dataset/
├── app/
│   ├── server.py                  # FastAPI backend (FTS5 search, verifier, live Tinker LoRA API)
│   └── static/index.html          # Editorial parchment UI (Fact-Checker, Scholar Q&A, Explorer, Help)
├── src/
│   ├── fetch_wikisource.py        # Pass 0: MediaWiki batch API fetcher (50 pages/req, 1,367 pages)
│   ├── build_corpus.py            # Pass 0: Wikitext cleaner → canonical CW-V#-###-P#### paragraphs
│   ├── verifier.py                # Deterministic SQLite FTS5 + exact-substring quote/ID verifier
│   ├── tinker_client.py           # OpenAI-compatible Tinker client, CostTracker & budget circuit breaker
│   ├── pass1_smoke.py             # Pass 1: $0 free-tier smoke test (Inkling-2-Mini:peft:65536:free)
│   ├── pass2_index.py             # Pass 2: Full-corpus concept graph & 317 Sanskrit terms (594B)
│   ├── pass3_generate.py          # Pass 3: Multi-model generation + hard verifier + MinHash dedup
│   ├── pass4_dpo_bench.py         # Pass 4: Leak-free 500-Q Vivekananda-Bench + DPO preference mining
│   ├── pass5_train_eval.py        # Pass 5: v1 Inkling-2-Mini SFT + StableReinforce RL + N=500 eval
│   ├── v2_build_hard_bench.py     # v2: 10-distractor Noisy-Retrieval & Closed-Book splits
│   ├── v2_train_eval.py           # v2/v2.1: Multi-mode SFT + RL + save_weights_external() PEFT export
│   ├── pass6_package.py           # Pass 6: zstd Parquet packaging + HF Dataset & Model Cards
│   └── push_to_hf.py              # Version-tagged Hugging Face Hub uploader (datasets & models)
├── docs/screenshots/              # Live HF Dataset, LoRA Model Card & Tinker Console captures
├── ARCHITECTURE.md                # Full system & data architecture
├── USER_GUIDE.md                  # End-user & developer manual
├── FIELD_NOTES.md                 # Complete chronological field notes, gotchas & spend ledger
├── pyproject.toml
└── .env.example
```

## Licensing
- **Source Corpus (`corpus`):** Public Domain (English Wikisource edition of *The Complete Works of Swami Vivekananda*).
- **Code, Verifier, Annotations, Benchmarks & Trained LoRA Adapters:** Apache 2.0.
