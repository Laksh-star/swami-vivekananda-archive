# Field Notes — *Complete Works of Swami Vivekananda* Verified Dataset, `Vivekananda-Bench` & `Inkling-2-Mini` LoRA

- **Date:** 2026-12-01
- **Workspace:** `/Users/ln-mini/.gemini/antigravity/scratch/vivekananda-tinker-dataset`
- **Hugging Face Dataset (`v1.0` & `v2.0`):** https://huggingface.co/datasets/Laksh99/vivekananda-complete-works-verified *(commits `234e292e` [v1.0], `926970a2` [v2.0])*
- **Hugging Face LoRA Adapter (`v2.0`):** https://huggingface.co/Laksh99/inkling-2-mini-vivekananda-v2-lora *(commit `566a845b`, 1.48 GB PEFT `adapter_model.safetensors`, Apache 2.0)*
- **Live Tinker Checkpoints:**
  - v1 SFT+RL (Oracle): `tinker://a03b08f7-7ad5-57c6-977c-54b709148ea7:train:0/sampler_weights/vivekananda_rl_final`
  - v2.1 SFT+RL (Hard Mode — Sampler): `tinker://e479b49e-662f-511a-bd22-0f737a93bc32:train:0/sampler_weights/vivekananda_v2_1_rl_final`
  - v2.1 SFT+RL (Hard Mode — External Export): `tinker://e479b49e-662f-511a-bd22-0f737a93bc32:train:0/external_weights/vivekananda_v2_1_rl_external`
- **Total Tinker Spend:** **\$19.40** across 10,786 API calls & 33.9M+ processed/trained tokens (leaving **~\$237.31** of \$256.71 credits remaining through Sep 4, 2027)

---

## 1. Why We Built This & Pipeline Architecture

Existing Hugging Face resources for *The Complete Works of Swami Vivekananda* (9 public-domain volumes, ~1.47M words) were limited to raw scraped text and vector dumps—with no citation-verified instruction dataset, no anti-hallucination quote-verification benchmark, and no open specialist adapter.

Using **Tinker** (`tinker==0.41.0`, `tinker-cookbook==0.7.1`) and open-weight frontier models (Apache 2.0 / MIT—avoiding closed-API training-output restrictions), we built a fully automated, resumable, budget-capped pipeline from raw Wikisource ingestion to live Hugging Face v2.0 publication:

```mermaid
flowchart LR
    P0["Pass 0: Wikisource Batch API<br/>1,367 pages → 17,396 paras<br/>SQLite FTS5 Verifier ($0)"] --> P1["Pass 1: Free Smoke Test<br/>Inkling-2-Mini:free<br/>28/28 Verbatim ($0)"]
    P1 --> P2["Pass 2: Corpus Index<br/>Inkling-2-Small 594B<br/>1,200 docs, 317 terms ($2.01)"]
    P2 --> P3["Pass 3: Multi-Model Gen<br/>Inkling-2-Small + gpt-oss-120b<br/>3,604 Verified Rows ($4.39)"]
    P3 --> P4["Pass 4: Splits & DPO<br/>2,526 SFT + 500 Bench<br/>1,172 DPO Pairs ($1.97)"]
    P4 --> P5["Pass 5: v1 LoRA + Eval<br/>SFT + StableReinforce RL<br/>N=500 Oracle Eval ($4.27)"]
    P5 --> V2["v2 / v2.1 Hard Mode<br/>10-Distractor RAG + Closed-Book<br/>External PEFT Export ($6.77)"]
    V2 --> HF["Hugging Face v2.0<br/>6 Parquet Splits +<br/>1.48 GB PEFT LoRA ($0)"]
```

---

## 2. Visual Evidence (Live Hugging Face & Tinker Console Captures)

### Live Hugging Face Dataset (`v2.0` — 22,594 rows · 6 Parquet Configs · Linked LoRA)
![Hugging Face Dataset Viewer and Card for Laksh99/vivekananda-complete-works-verified](docs/screenshots/01_hf_dataset_v2.png)

### Live Downloadable PEFT LoRA Adapter (`Laksh99/inkling-2-mini-vivekananda-v2-lora`)
![Hugging Face Model Card and Model Tree for Laksh99/inkling-2-mini-vivekananda-v2-lora](docs/screenshots/02_hf_lora_model_v2.png)

### Tinker Console — Saved `Inkling-2-Mini` Checkpoints (`external`, `sampler`, `training`)
![Tinker Console Checkpoints showing v1, v2, and v2.1 Inkling-2-Mini checkpoints](docs/screenshots/03_tinker_checkpoints.png)

### Tinker Console — v2.1 Hard-Mode Training Run Metrics (`e479b49e` · \$2.40 · 2.12K tok/s)
![Tinker Console Session Details for v2.1 Hard-Mode SFT+RL run e479b49e](docs/screenshots/04_tinker_v2_1_session.png)

---

## 3. Pass-by-Pass Build Summary

| Stage | Script | Models Used | Output / Key Metrics | Spend |
| :--- | :--- | :--- | :--- | :---: |
| **Pass 0** | `src/fetch_wikisource.py`, `src/build_corpus.py`, `src/verifier.py` | Local CPU | **1,367 / 1,367** pages fetched → **1,289 docs**, **17,396 paragraphs** (`CW-V1-001-P0001`…), **1,468,734 words**, **0 leftover wiki templates**, SQLite FTS5 + exact-substring DB built | **\$0.00** |
| **Pass 1** | `src/pass1_smoke.py` | `Inkling-2-Mini:peft:65536:free` | Enumerated 41 supported Tinker SDK models; validated 10 chapters across Vols 1–9 → **28/28 (100.0%)** verbatim pass rate after fixes | **\$0.00** |
| **Pass 2** | `src/pass2_index.py` | `Inkling-2-Small` (594B) | Indexed **1,200 / 1,200** eligible docs (**0 errors**, 15m 25s) → **15 cross-volume thematic clusters** + **317 multi-doc Sanskrit/Vedanta term clusters** | **\$2.01** |
| **Pass 3** | `src/pass3_generate.py` | `Inkling-2-Small` (2,611) + `gpt-oss-120b` (982) + `Nemotron-3.5` (11) | **3,623 raw → 3,604 MinHash-deduplicated rows** (**97.8% verbatim pass rate**; 78 hard-rejected drafts saved as hard negatives): `qa` 1,927, `cross_volume` 791, `concept_epistle` 654, `fact_check` 232 | **\$4.39** |
| **Pass 4** | `src/pass4_dpo_bench.py` | Challenger: `Inkling-2-Mini`; Judge: `Inkling-2-Small` | Leak-free split by `task_id`: **2,526 `sft_verified`** + **500 `Vivekananda-Bench`**; mined **1,172 high-contrast DPO pairs** (**0 errors**, 11m 14s) | **\$1.97** |
| **Pass 5 (v1)** | `src/pass5_train_eval.py` | `Inkling-2-Mini` (rank 32) vs `Inkling-2-Small` | 80 SFT steps (`NLL 0.6917 → 0.4382`) + 20 live `StableReinforce` RL steps (**\$0.38**) + **2,000** held-out evals (4 models × 500) | **\$4.27** |
| **v2 / v2.1 Hard Mode** | `src/v2_build_hard_bench.py`, `src/v2_train_eval.py` | `Inkling-2-Mini` (rank 32) vs `Inkling-2-Small` | Built 10-distractor Noisy Retrieval (avg 11.88 passages) & Closed-Book splits; ran v2 ablation + fixed v2.1 (80 SFT + 28 `StableReinforce` RL) + `save_weights_external()` PEFT download (**1.48 GB**) + 1,500 Hard-Mode evals | **\$6.77** |
| **Pass 6 & HF Publish** | `src/pass6_package.py`, `src/push_to_hf.py` | Local CPU + HF Hub API | Packaged **6 zstd Parquet configs** (10.7 MB total) + Dataset Card + LoRA Model Card; tagged `v1.0` & `v2.0` on Hugging Face | **\$0.00** |
| **Total** | — | — | **10,786 API calls · 12.1M prompt (2.8M cached) · 10.9M completion · 11.1M train tokens** | **\$19.40** |

---

## 4. Field Gotchas Caught & Fixed

Six concrete production issues surfaced during execution—each fixed cleanly in code so future runs of this pipeline won't hit them:

1. **Wikisource `action=parse` 429 Throttling → Batch Wikitext API (50× fewer calls)**
   - *Symptom:* Per-page `action=parse` with 8 threads triggered HTTP 429s (~100 silent drops in 4 minutes).
   - *Fix:* Confirmed Complete Works pages are plain wikitext (0 ProofreadPage `<pages>` transclusions) and switched `src/fetch_wikisource.py` to batched `action=query&prop=revisions&rvprop=content` (50 pageids/request). All 1,367 pages downloaded in ~2 minutes with **0 errors**.
2. **Reasoning-Token Saturation on `Inkling-2` & `Nemotron-3.5` (`content=""`)**
   - *Symptom:* `Inkling-2-Mini` and `NVIDIA-Nemotron-3.5-Super-VL-120B` exhausted `max_tokens` inside `reasoning_content`, returning empty `message.content` (`len=0`).
   - *Fix:* Passed `reasoning_effort="low"` + `max_tokens=4096–4500` in `src/tinker_client.py` for `Inkling-2` & `gpt-oss`, and swapped Pass 3's secondary model from `Nemotron-3.5` (4,446 avg comp tokens) to `openai/gpt-oss-120b` (`reasoning_effort="low"`), boosting throughput 5× and cutting per-task cost 3×.
3. **Inline Quote-Parity Regex Desync in `verifier.py`**
   - *Symptom:* Matching only quotes `>= 18 chars` skipped short quotes like `"very well"`, pairing a closing quote with the next opening quote and falsely flagging intervening prose.
   - *Fix:* Updated `QUOTE_SPAN_RE` in `src/verifier.py` to match all balanced double-quoted spans left-to-right first, filtering `< 5 words` afterward → Pass 1 jumped from `85.7%` to **100.0% (28/28)**.
4. **SQLite Multi-Threaded Contention in `CorpusVerifier`**
   - *Symptom:* Sharing one `sqlite3.Connection(..., check_same_thread=False)` across 24 worker threads threw `sqlite3.InterfaceError: bad parameter or other API misuse`.
   - *Fix:* Switched `src/verifier.py` to a `threading.local()` connection property → Pass 4 completed 1,500 concurrent DPO prompts with **0 errors**.
5. **Tinker SDK v0.41 Exact Contracts for `Inkling-2-Mini` & `StableReinforce`**
   - Thinking Machines' native models reject `tc.get_tokenizer()` → use `tinker_cookbook.tokenizer_utils.get_tokenizer(model_name)` with recommended `tml_v0` renderer (and `hyperparam_utils.get_lr` = `5.4e-4`).
   - `loss_fn="stable_reinforce"` takes exact keys `['advantages', 'logprobs', 'target_tokens']` (no `mask` key), requires `Datum.with_provenance(model_input=..., loss_fn_inputs=...)`, and requires `tc.save_weights_and_get_sampling_client(record_stability_info=True)`.
   - Resumable training requires `save_state()` (`weights/`), whereas downloadable PEFT LoRAs (`adapter_config.json` + `adapter_model.safetensors`) require `save_weights_external()` (`external_weights/`)—not `sampler_weights/`.
6. **Closed-Book *Forced-Quotation Hallucination* (v2 → v2.1 Scientific Finding)**
   - *Symptom:* In v2, training closed-book SFT with gold verbatim quotes from unseen paragraphs taught `Inkling-2-Mini` to *always* emit quoted spans from memory—boosting Volume Recall **+11 pts (`19.0% → 30.0%`)** but collapsing `zero_fabricated_quotes` from **97.2% → 17.6%**.
   - *Fix:* In v2.1, stripped quotation marks and set `quoted_phrases: []` on closed-book SFT targets while keeping `volumes_referenced` and fake-quote trap abstention. Quote honesty recovered **+72.0 pts (`17.6% → 89.6%`)** and strict pass recovered **+70.4 pts (`17.6% → 88.0%`)** while preserving **+10.0 pts** Volume Recall (`29.0%`).

---

## 5. `Vivekananda-Bench` v2.0 Results

### Mode 1 — Oracle Open-Book (Exact Gold Paragraphs Provided, N = 500)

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

## 6. Deliverable Inventory & Reusable Playbook

### Published Parquet Splits (`data/final/data/`)
| Config / File | Rows | Compressed Size | Purpose |
| :--- | :---: | :---: | :--- |
| `corpus-00000-of-00001.parquet` | 17,396 | 3.5 MB | Canonical 9-volume paragraph corpus (`CW-V#-###-P####`) |
| `sft_verified-00000-of-00001.parquet` | 2,526 | 2.9 MB | 100% verbatim-verified multi-model SFT split |
| `dpo_pairs-00000-of-00001.parquet` | 1,172 | 1.9 MB | High-contrast `(chosen, rejected)` preference pairs |
| `benchmark-00000-of-00001.parquet` | 500 | 615 KB | `Vivekananda-Bench` Mode 1 (Oracle Open-Book) |
| `benchmark_noisy_retrieval-00000-of-00001.parquet` | 500 | 1.5 MB | `Vivekananda-Bench` Mode 2 (10-Distractor Noisy RAG) |
| `benchmark_closed_book-00000-of-00001.parquet` | 500 | 297 KB | `Vivekananda-Bench` Mode 3 (Zero-Context Closed-Book) |

### Reusing This Pipeline on Another Corpus (~\$15–\$20 / ~1 Hour)
Swap only `src/fetch_wikisource.py` (e.g., to *Collected Works of Mahatma Gandhi*, *Upanishads / Gita commentaries*, *Constituent Assembly Debates*, or a technical manual) and keep `build_corpus.py → verifier.py → pass1_smoke.py → pass2_index.py → pass3_generate.py → pass4_dpo_bench.py → v2_build_hard_bench.py → v2_train_eval.py → pass6_package.py → push_to_hf.py` intact. With **~\$237** left in Tinker credits, you have enough budget to replicate this full release **10+ times** on new domains.
