<div align="center">

# Swami Vivekananda Archive

### Verified Complete Works · 9-Language Quote Fact-Checker · 4-Mode `Vivekananda-Bench` · `Inkling-2-Mini` LoRA

🌐 **English** · [हिन्दी](docs/i18n/README.hi.md) · [বাংলা](docs/i18n/README.bn.md) · [தமிழ்](docs/i18n/README.ta.md) · [తెలుగు](docs/i18n/README.te.md) · [ಕನ್ನಡ](docs/i18n/README.kn.md) · [മലയാളം](docs/i18n/README.ml.md) · [मराठी](docs/i18n/README.mr.md) · [ગુજરાતી](docs/i18n/README.gu.md)

<!-- Horizontal Status & Releases Bar -->
[![Live App](https://img.shields.io/badge/Live%20App-swami--vivekananda--archive.vercel.app-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://swami-vivekananda-archive.vercel.app)
[![Dataset v3.0](https://img.shields.io/badge/Dataset%20v3.0-9%20Languages%20%C2%B7%2023.6K%20Rows-B45309?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/Laksh99/vivekananda-complete-works-verified)
[![Indic LoRA v3.0](https://img.shields.io/badge/PEFT%20LoRA%20v3.0-8%20Indic%20Langs-047857?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/Laksh99/inkling-2-mini-vivekananda-v3-indic-lora)
[![English LoRA v2.0](https://img.shields.io/badge/PEFT%20LoRA%20v2.0-English-065F46?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/Laksh99/inkling-2-mini-vivekananda-v2-lora)
[![License](https://img.shields.io/badge/License-Public%20Domain%20%2F%20Apache%202.0-334155?style=for-the-badge)](#licensing)

<!-- Horizontal Tools & Tech Stack Bar -->
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![Tinker SDK](https://img.shields.io/badge/Tinker%20SDK-v0.41%20%C2%B7%20StableReinforce-B45309?style=flat-square)
![Inkling-2](https://img.shields.io/badge/Models-Inkling--2--Small%20%C2%B7%20Inkling--2--Mini%20%C2%B7%20gpt--oss--120b-1C1917?style=flat-square)
![SQLite FTS5](https://img.shields.io/badge/SQLite-FTS5%20Verifier-003B57?style=flat-square&logo=sqlite&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Study%20App-009688?style=flat-square&logo=fastapi&logoColor=white)
![Apache Parquet](https://img.shields.io/badge/Parquet-PyArrow%20zstd-50ABF1?style=flat-square&logo=apache&logoColor=white)
![PEFT](https://img.shields.io/badge/PEFT-Safetensors%20LoRA-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![Wikisource](https://img.shields.io/badge/Source-English%20Wikisource%20(9%20Vols)-44403C?style=flat-square&logo=wikipedia&logoColor=white)

<br/>

**[Architecture Overview](#architecture-overview)** &nbsp;·&nbsp;
**[Published Assets](#live-published-assets)** &nbsp;·&nbsp;
**[Study App](#study-app--quote-fact-checker)** &nbsp;·&nbsp;
**[Benchmarks](#vivekananda-bench-v20-results)** &nbsp;·&nbsp;
**[Quick Start](#quick-start)** &nbsp;·&nbsp;
**[Detailed Architecture](ARCHITECTURE.md)** &nbsp;·&nbsp;
**[User Guide](USER_GUIDE.md)** &nbsp;·&nbsp;
**[Field Notes](FIELD_NOTES.md)**

</div>

---

> [!IMPORTANT]
> **Built end-to-end on Tinker using open-weight models only (Apache 2.0 / MIT).** Every row in `sft_verified` and `Vivekananda-Bench` is audited deterministically against all **17,396 canonical paragraphs** across the 9 public-domain volumes of *The Complete Works of Swami Vivekananda*—zero fabricated quotes, zero closed-API training-output restrictions.

---

## Architecture Overview

![Swami Vivekananda Archive End-to-End Horizontal Architecture Overview](docs/architecture-overview.svg)

> [!TIP]
> For detailed sequence diagrams, SQLite FTS5 normalization rules, `StableReinforce` provenance contracts, and the *Forced-Quotation Hallucination* ablation, see **[ARCHITECTURE.md](ARCHITECTURE.md)**.

---

## Live Published Assets

| Asset | Location | Contents & Scale | License |
| :--- | :--- | :--- | :--- |
| **Hugging Face Dataset (`v1.0`–`v3.0`)** | [Laksh99/vivekananda-complete-works-verified](https://huggingface.co/datasets/Laksh99/vivekananda-complete-works-verified) | 8 zstd Parquet configs (**23,595 rows**, 13.4 MB): English (`corpus`, `sft_verified`, `dpo_pairs`, 3-mode benchmarks) + 8-language Indic (`indic_sft_verified`, `benchmark_indic`) | Public Domain (`corpus`) / Apache 2.0 |
| **Downloadable PEFT LoRA (`v3.0` Indic)** | [Laksh99/inkling-2-mini-vivekananda-v3-indic-lora](https://huggingface.co/Laksh99/inkling-2-mini-vivekananda-v3-indic-lora) | Rank-32 8-language Indic LoRA on `thinkingmachines/Inkling-2-Mini` (**1.48 GB** Safetensors, #1 `94.1%` script adherence & #1 `90.2%` gold recall) | Apache 2.0 |
| **Downloadable PEFT LoRA (`v2.0` English)** | [Laksh99/inkling-2-mini-vivekananda-v2-lora](https://huggingface.co/Laksh99/inkling-2-mini-vivekananda-v2-lora) | Rank-32 English Hard-Mode LoRA on `thinkingmachines/Inkling-2-Mini` (**1.48 GB** Safetensors via `save_weights_external()`) | Apache 2.0 |
| **Swami Vivekananda Archive (Live App)** | [swami-vivekananda-archive.vercel.app](https://swami-vivekananda-archive.vercel.app) · [`app/server.py`](app/server.py) | Live 9-language Vercel FastAPI web app with instant & cross-lingual quote fact-checker, live Tinker LoRA / 594B Q&A, one-click Source Drawer translation & 9-volume explorer | Apache 2.0 |

![Hugging Face Dataset Viewer for Laksh99/vivekananda-complete-works-verified](docs/screenshots/01_hf_dataset_v2.png)

---

## Study App & Quote Fact-Checker

| Tab | What It Does | Powered By |
| :--- | :--- | :--- |
| **1. Quote Fact-Checker** | Verifies any attributed quote verbatim across all 17,396 paragraphs in **~30–70 ms**, surfaces closest authentic passages, and optionally contrasts via live Tinker v2.1 LoRA | `CorpusVerifier` (SQLite FTS5) + Tinker API |
| **2. Cross-Volume Scholar Q&A** | Retrieves up to 10 diverse passages across Volumes 1–9, generates a grounded scholarly answer, audits every inline `[CW-...]` quote live, and opens a slide-over Source Passage Drawer on click | Live `v2.1 Inkling-2-Mini` LoRA / `Inkling-2-Small 594B` / Free Mini |
| **3. 9-Volume & Sanskrit Explorer** | Browses **15 thematic clusters**, **317 multi-doc Sanskrit/Vedanta terms**, and full-text search across all 1,289 documents | Pass 2 Concept Graph + SQLite FTS5 |
| **4. User Guide & Help** | In-app reference for `[CW-V#-###-P####]` citation IDs, verifier badges, model selection, and 19th-century spelling/ellipsis tips | Built directly into `index.html` (`? User Guide`) |

---

## `Vivekananda-Bench` v3.0 Results

> [!NOTE]
> **Highlights:** On Oracle Open-Book (`N=500`), our 26B looped `Inkling-2-Mini` SFT+RL LoRA **matched the 22× larger 594B `Inkling-2-Small`** on exact verbatim citation accuracy (**97.56% vs. 97.56%**). On Closed-Book (`N=250`), fixing *Forced-Quotation Hallucination* (`v2 → v2.1`) recovered **+72.0 pts** in quote honesty (**17.6% → 89.6%**). On **`Vivekananda-Bench-Indic` (`Mode 4`, 8 Indian languages, `N=320`)**, English-only `v2.1` LoRA suffered `-18.4 pts` script drift (`91.9% → 73.4%`), whereas our 8-language **`v3.0` Indic LoRA** recovered **+20.6 pts** to achieve **#1 Script Adherence (`94.1%`)** and **#1 Gold Recall (`90.2%`)**, beating 594B `Inkling-2-Small` on both axes.

<details open>
<summary><strong>Mode 4 — <code>Vivekananda-Bench-Indic</code> (8 Indian Languages, 8-Passage Distractors + Quote Traps, N = 320)</strong></summary>

| Model | Strict Pass | Script Adherence | Gold Recall | Distractor-Free | Trap Acc | Avg Reward |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Inkling-2-Mini` (26B looped) | 72.8% | 91.9% | 87.5% | 73.4% | **93.8%** | 0.9122 |
| `v2.1` English LoRA *(cross-lingual drift)* | 59.1% | 73.4% | 87.1% | **75.6%** | 56.3% | 0.5105 |
| **`v3.0` Indic SFT+RL LoRA *(published)*** | 68.8% | **94.1%** | **90.2%** | 71.9% | 32.8% | 0.7716 |
| `v3.1` Indic LoRA *(4× trap-upsampling ablation)* | 64.7% | 85.6% | 78.1% | 65.6% | 42.2% | 0.6462 |
| Base `Inkling-2-Small` (594B MoE) | **74.1%** | 91.9% | 88.3% | **75.6%** | 92.2% | **0.9369** |

</details>

<details open>
<summary><strong>Mode 1 — Oracle Open-Book (Exact Gold Paragraphs Provided, N = 500)</strong></summary>

| Model | Verifier Pass Rate | Exact Citation Rate | Fake-Quote Trap Acc | Avg Reward |
| :--- | :---: | :---: | :---: | :---: |
| Base `Inkling-2-Mini` (26B looped) | 97.0% | 96.67% | 100.0% | 1.1675 |
| v1 SFT `Inkling-2-Mini` LoRA | 96.4% | 96.22% | 100.0% | 1.1899 |
| **v1 SFT+RL `Inkling-2-Mini` LoRA (`StableReinforce`)** | **97.6%** | **97.56%** | 98.0% | **1.2125** |
| Base `Inkling-2-Small` (594B MoE) | 97.8% | **97.56%** | 100.0% | 1.2285 |

</details>

<details open>
<summary><strong>Mode 2 — Hard Noisy-Retrieval (10 Cross-Document FTS5 Distractors, N = 250)</strong></summary>

| Model | Strict Pass (Gold + Distractor-Free) | Gold Recall | Distractor-Free | Fake-Quote Trap Acc | Avg Reward |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base `Inkling-2-Mini` (26B looped) | **78.8%** | 96.5% | **79.6%** | 100.0% | **1.0826** |
| v2 SFT+RL `Inkling-2-Mini` LoRA | 75.6% | **97.5%** | 78.0% | 96.0% | 1.0810 |
| v2.1 SFT+RL `Inkling-2-Mini` LoRA | 74.0% | 97.0% | 77.6% | 94.0% | 1.0458 |
| Base `Inkling-2-Small` (594B MoE) | 73.6% | 99.0% | 73.6% | 100.0% | 1.0592 |

</details>

<details open>
<summary><strong>Mode 3 — Closed-Book Zero-Context Recall &amp; Anti-Hallucination (N = 250)</strong></summary>

| Model | Strict Pass | Zero Fabricated Quotes | Fake-Quote Trap Acc | Volume Recall | Avg Reward |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base `Inkling-2-Mini` (26B looped) | **93.2%** | 97.2% | 94.0% | 19.0% | 0.7484 |
| v2 SFT+RL LoRA *(forced-quote ablation)* | 17.6% | 17.6% | 18.0% | **30.0%** | -0.6276 |
| **v2.1 SFT+RL LoRA *(fixed — published)*** | **88.0%** | **89.6%** | 70.0% | **29.0%** | 0.6928 |
| Base `Inkling-2-Small` (594B MoE) | 92.4% | **98.8%** | 94.0% | **52.5%** | **0.8720** |

</details>

---

## Quick Start

### 1. Setup Environment
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e . fastapi uvicorn
cp .env.example .env
# Add TINKER_API_KEY (and optional HF_TOKEN) to .env
```

### 2. Build Local Canonical Corpus & Verifier DB
```bash
.venv/bin/python src/fetch_wikisource.py --batch-size 50
.venv/bin/python src/build_corpus.py
.venv/bin/python src/verifier.py
```

### 3. Launch the Study App & Quote Fact-Checker
```bash
.venv/bin/uvicorn server:app --app-dir app --host 127.0.0.1 --port 8787
# Open http://127.0.0.1:8787
```

### 4. Load the Published Hugging Face Dataset
```python
from datasets import load_dataset

corpus = load_dataset("Laksh99/vivekananda-complete-works-verified", "corpus", split="train")
sft    = load_dataset("Laksh99/vivekananda-complete-works-verified", "sft_verified", split="train")
dpo    = load_dataset("Laksh99/vivekananda-complete-works-verified", "dpo_pairs", split="train")
noisy  = load_dataset("Laksh99/vivekananda-complete-works-verified", "benchmark_noisy_retrieval", split="test")
```

---

## Documentation & Repo Map

| Document / Folder | Description |
| :--- | :--- |
| **[ARCHITECTURE.md](ARCHITECTURE.md)** | Detailed pipeline & runtime sequence diagrams, verifier algorithm, and Tinker SDK v0.41 RL contracts |
| **[USER_GUIDE.md](USER_GUIDE.md)** | End-user guide for the Study App, canonical citation IDs, Python dataset loading, and LoRA serving |
| **[FIELD_NOTES.md](FIELD_NOTES.md)** | Chronological build notes, engineering gotchas fixed, live screenshots, and full cost ledger |
| [`app/`](app/) | FastAPI backend (`server.py`) + editorial single-page UI (`static/index.html`) |
| [`src/`](src/) | Full resumable pipeline (`fetch_wikisource.py` → `pass1_smoke.py` → … → `v2_train_eval.py` → `push_to_hf.py`) |
| [`docs/screenshots/`](docs/screenshots/) | Live captures of HF Dataset Viewer, LoRA Model Card, Tinker Checkpoints & Session Metrics |

---

## Licensing

- **Source Corpus (`corpus`):** Public Domain (English Wikisource edition of *The Complete Works of Swami Vivekananda*).
- **Code, Verifier, Annotations, Benchmarks & Trained LoRA Adapters:** Apache 2.0.
