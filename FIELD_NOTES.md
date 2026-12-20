# Field Notes — *Swami Vivekananda Archive*: Verified Dataset, 4-Mode `Vivekananda-Bench` (`v1.0`–`v3.0`), `Inkling-2-Mini` LoRAs & 9-Language Production App

- **Dates:** 2026-12-01 – 2026-12-20
- **Workspace:** `/Users/ln-mini/.gemini/antigravity/scratch/vivekananda-tinker-dataset`
- **Live 9-Language Web App (Vercel Production):** https://swami-vivekananda-archive.vercel.app *(English + हिन्दी, বাংলা, தமிழ், తెలుగు, ಕನ್ನಡ, മലയാളം, मराठी, ગુજરાતી)*
- **Public GitHub Repo:** https://github.com/Laksh-star/swami-vivekananda-archive
- **Published X Article (Part 1):** https://x.com/LakshOnline/status/2131046691138830481
- **Hugging Face Dataset (`v1.0`–`v3.0`, 8 Parquet Configs, 23,595 Rows):** https://huggingface.co/datasets/Laksh99/vivekananda-complete-works-verified *(commits `234e292e` [v1.0], `926970a2` [v2.0], `00c6ec4e` [v3.0])*
- **Hugging Face English PEFT LoRA (`v2.0`):** https://huggingface.co/Laksh99/inkling-2-mini-vivekananda-v2-lora *(1.48 GB Safetensors, Apache 2.0)*
- **Hugging Face 8-Language Indic PEFT LoRA (`v3.0`):** https://huggingface.co/Laksh99/inkling-2-mini-vivekananda-v3-indic-lora *(commit `fa0cb4ca`, 1.48 GB Safetensors, Apache 2.0)*
- **Live Tinker Checkpoints:**
  - v1 SFT+RL (Oracle English): `tinker://a03b08f7-7ad5-57c6-977c-54b709148ea7:train:0/sampler_weights/vivekananda_rl_final`
  - v2.1 SFT+RL (Hard-Mode English — Sampler): `tinker://e479b49e-662f-511a-bd22-0f737a93bc32:train:0/sampler_weights/vivekananda_v2_1_rl_final`
  - v3.0 SFT+RL (8-Language Indic — Sampler, Published): `tinker://fd1f43c2-93e4-5694-89ea-c643cd12b56b:train:0/sampler_weights/vivekananda_v3_indic_rl_final`
  - v3.0 SFT+RL (8-Language Indic — External Export): `tinker://fd1f43c2-93e4-5694-89ea-c643cd12b56b:train:0/external_weights/vivekananda_v3_indic_rl_external`
  - v3.1 SFT+RL (Trap-Upsampling Ablation): `tinker://f8e8d8ca-0958-510f-ab34-e018153e7d29:train:0/sampler_weights/vivekananda_v3_1_indic_rl_final`
- **Grand Total Tinker Compute (`v1.0`–`v3.1`):** **\$27.72** across **14,155 API calls** & **48.08M+ total tokens** (15.9M prompt / 3.45M cached / 14.1M completion / 18.0M train)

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
| **Pass 0** | [fetch_wikisource.py](src/fetch_wikisource.py), [build_corpus.py](src/build_corpus.py), [verifier.py](src/verifier.py) | Local CPU | **1,367 / 1,367** pages fetched → **1,289 docs**, **17,396 paragraphs** (`CW-V1-001-P0001`…), **1,468,734 words**, **0 leftover wiki templates**, SQLite FTS5 + exact-substring DB built | **\$0.00** |
| **Pass 1** | [pass1_smoke.py](src/pass1_smoke.py) | `Inkling-2-Mini:peft:65536:free` | Enumerated 41 supported Tinker SDK models; validated 10 chapters across Vols 1–9 → **28/28 (100.0%)** verbatim pass rate after fixes | **\$0.00** |
| **Pass 2** | [pass2_index.py](src/pass2_index.py) | `Inkling-2-Small` (594B) | Indexed **1,200 / 1,200** eligible docs (**0 errors**, 15m 25s) → **15 cross-volume thematic clusters** + **317 multi-doc Sanskrit/Vedanta term clusters** | **\$2.01** |
| **Pass 3** | [pass3_generate.py](src/pass3_generate.py) | `Inkling-2-Small` (2,611) + `gpt-oss-120b` (982) + `Nemotron-3.5` (11) | **3,623 raw → 3,604 MinHash-deduplicated rows** (**97.8% verbatim pass rate**; 78 hard-rejected drafts saved as hard negatives): `qa` 1,927, `cross_volume` 791, `concept_epistle` 654, `fact_check` 232 | **\$4.39** |
| **Pass 4** | [pass4_dpo_bench.py](src/pass4_dpo_bench.py) | Challenger: `Inkling-2-Mini`; Judge: `Inkling-2-Small` | Leak-free split by `task_id`: **2,526 `sft_verified`** + **500 `Vivekananda-Bench`**; mined **1,172 high-contrast DPO pairs** (**0 errors**, 11m 14s) | **\$1.97** |
| **Pass 5 (v1)** | [pass5_train_eval.py](src/pass5_train_eval.py) | `Inkling-2-Mini` (rank 32) vs `Inkling-2-Small` | 80 SFT steps (`NLL 0.6917 → 0.4382`) + 20 live `StableReinforce` RL steps (**\$0.38**) + **2,000** held-out evals (4 models × 500) | **\$4.27** |
| **v2 / v2.1 Hard Mode** | [v2_build_hard_bench.py](src/v2_build_hard_bench.py), [v2_train_eval.py](src/v2_train_eval.py) | `Inkling-2-Mini` (rank 32) vs `Inkling-2-Small` | Built 10-distractor Noisy Retrieval (avg 11.88 passages) & Closed-Book splits; ran v2 ablation + fixed v2.1 (80 SFT + 28 `StableReinforce` RL) + `save_weights_external()` PEFT download (**1.48 GB**) + 1,500 Hard-Mode evals | **\$6.77** |
| **Pass 6 & HF Publish** | [pass6_package.py](src/pass6_package.py), [push_to_hf.py](src/push_to_hf.py) | Local CPU + HF Hub API | Packaged **6 zstd Parquet configs** (10.7 MB total) + Dataset Card + LoRA Model Card; tagged `v1.0` & `v2.0` on Hugging Face | **\$0.00** |
| **Total** | — | — | **10,786 API calls · 12.1M prompt (2.8M cached) · 10.9M completion · 11.1M train tokens** | **\$19.40** |

---

## 4. Field Gotchas Caught & Fixed

Six concrete production issues surfaced during execution—each fixed cleanly in code so future runs of this pipeline won't hit them:

1. **Wikisource `action=parse` 429 Throttling → Batch Wikitext API (50× fewer calls)**
   - *Symptom:* Per-page `action=parse` with 8 threads triggered HTTP 429s (~100 silent drops in 4 minutes).
   - *Fix:* Confirmed Complete Works pages are plain wikitext (0 ProofreadPage `<pages>` transclusions) and switched [fetch_wikisource.py](src/fetch_wikisource.py) to batched `action=query&prop=revisions&rvprop=content` (50 pageids/request). All 1,367 pages downloaded in ~2 minutes with **0 errors**.
2. **Reasoning-Token Saturation on `Inkling-2` & `Nemotron-3.5` (`content=""`)**
   - *Symptom:* `Inkling-2-Mini` and `NVIDIA-Nemotron-3.5-Super-VL-120B` exhausted `max_tokens` inside `reasoning_content`, returning empty `message.content` (`len=0`).
   - *Fix:* Passed `reasoning_effort="low"` + `max_tokens=4096–4500` in [tinker_client.py](src/tinker_client.py) for `Inkling-2` & `gpt-oss`, and swapped Pass 3's secondary model from `Nemotron-3.5` (4,446 avg comp tokens) to `openai/gpt-oss-120b` (`reasoning_effort="low"`), boosting throughput 5× and cutting per-task cost 3×.
3. **Inline Quote-Parity Regex Desync in `verifier.py`**
   - *Symptom:* Matching only quotes `>= 18 chars` skipped short quotes like `"very well"`, pairing a closing quote with the next opening quote and falsely flagging intervening prose.
   - *Fix:* Updated `QUOTE_SPAN_RE` in [verifier.py](src/verifier.py) to match all balanced double-quoted spans left-to-right first, filtering `< 5 words` afterward → Pass 1 jumped from `85.7%` to **100.0% (28/28)**.
4. **SQLite Multi-Threaded Contention in `CorpusVerifier`**
   - *Symptom:* Sharing one `sqlite3.Connection(..., check_same_thread=False)` across 24 worker threads threw `sqlite3.InterfaceError: bad parameter or other API misuse`.
   - *Fix:* Switched [verifier.py](src/verifier.py) to a `threading.local()` connection property → Pass 4 completed 1,500 concurrent DPO prompts with **0 errors**.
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

> *Takeaway:* 20 steps of live `StableReinforce` RL (\$0.38) pushed our 26B looped LoRA to **match the 22× larger 594B model on exact verbatim citation accuracy (97.56%)**, while exposing that oracle open-book is nearly saturated (~97.6%).

### Mode 2 — Hard Noisy-Retrieval (10 Cross-Document FTS5 Distractors, N = 250)

| Model | Strict Pass (Gold + Distractor-Free) | Gold Recall | Distractor-Free | Fake-Quote Trap Acc | Avg Reward |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base `Inkling-2-Mini` (26B looped) | **78.8%** | 96.5% | **79.6%** | 100.0% | **1.0826** |
| v2 SFT+RL `Inkling-2-Mini` LoRA | 75.6% | **97.5%** | 78.0% | 96.0% | 1.0810 |
| v2.1 SFT+RL `Inkling-2-Mini` LoRA | 74.0% | 97.0% | 77.6% | 94.0% | 1.0458 |
| Base `Inkling-2-Small` (594B MoE) | 73.6% | 99.0% | 73.6% | 100.0% | 1.0592 |

> *Takeaway:* Adding 10 topically similar cross-document distractors broke saturation cleanly—594B `Inkling-2-Small` dropped **24.2 pts (`97.8% → 73.6%`)** due to over-citing distractors (`73.6%` distractor-free), while the 48-effective-layer looped 26B `Inkling-2-Mini` models were consistently more distractor-disciplined (`77.6%–79.6%`).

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

### Key Local Files
- Dataset Card & Release Manifest: [README.md](data/final/README.md) · [release_manifest.json](data/final/release_manifest.json)
- Downloaded PEFT Adapter (`v2.1`): [tinker_archive_v2_1/README.md](adapters/inkling2_mini_vivekananda_v2/tinker_archive_v2_1/README.md) (`adapter_config.json` + 1.48 GB `adapter_model.safetensors`)
- Canonical Corpus & Exact Verifier DB: [manifest.json](data/canonical/manifest.json) · [verifier.py](src/verifier.py)
- Full Token & USD Audit Ledger: [cost_ledger.jsonl](data/passes/cost_ledger.jsonl)

### Reusing This Pipeline on Another Corpus
Swap [fetch_wikisource.py](src/fetch_wikisource.py) as the main adaptation point (e.g., to *Collected Works of Mahatma Gandhi*, *Upanishads / Gita commentaries*, *Constituent Assembly Debates*, or a technical manual) and keep `build_corpus.py → verifier.py → pass1_smoke.py → pass2_index.py → pass3_generate.py → pass4_dpo_bench.py → v2_build_hard_bench.py → v2_train_eval.py → v3_build_indic_dataset.py → v3_train_eval_indic.py → v3_package_hf.py → push_to_hf.py` intact; exact compute costs and verification needs vary by domain.

---

## 7. Part II — Live 9-Language Web App (Vercel) & `v3.0` Indic Multilingual Release

After shipping `v2.0`, we turned the verified corpus and live Tinker adapters into a public production web app (**Swami Vivekananda Archive**), localized it across **9 languages** (`English + 8 major Indian languages`), audited Indian-language Wikisources, built **`Vivekananda-Bench-Indic` (`v3.0`)**, trained and exported an **8-language `Inkling-2-Mini` PEFT LoRA**, and ran a **5-model cross-lingual ablation**.

### Visual Evidence — Live Production App & Hugging Face `v3.0`

#### 1. Live Vercel Production App — Editorial Line-Art Portrait Hero (`swami-vivekananda-archive.vercel.app`)
![Swami Vivekananda Archive live English editorial hero with fine-line ink portrait and clickable CW-V3-033-P0024 citation](docs/screenshots/05_live_vercel_en_hero.png)

#### 2. Live Hindi Cross-Lingual Quote Fact-Checker (`/?lang=hi` · Authentic Teaching + Verbatim English Source Highlight)
![Swami Vivekananda Archive live Hindi cross-lingual fact-checker verifying Strength is life weakness is death against CW-V2-051-P0008](docs/screenshots/07_live_vercel_hi_factcheck.png)

#### 3. Live Tamil Cross-Volume Scholar Q&A (`/?lang=ta` · 100% Live Verifier Pass Across 8 Canonical Passages)
![Swami Vivekananda Archive live Tamil cross-volume Scholar Q&A with 100 percent verifier pass across 8 canonical passages](docs/screenshots/06_live_vercel_ta_qa.png)

#### 4. Live Hugging Face Dataset `v3.0` (`Subset (8)` · 9 Languages · Both English & Indic Adapters Linked)
![Hugging Face Dataset Viewer v3.0 showing 9 languages, 8 Parquet configs, and linked v2 and v3-indic LoRA adapters](docs/screenshots/08_hf_dataset_v3.png)

#### 5. Live Downloadable 8-Language Indic PEFT LoRA (`Laksh99/inkling-2-mini-vivekananda-v3-indic-lora`)
![Hugging Face Model Card for Laksh99/inkling-2-mini-vivekananda-v3-indic-lora with clean PEFT base model link](docs/screenshots/09_hf_lora_v3_indic.png)

---

### Indian-Language Wikisource Audit (`src/v3_audit_indic_wikisource.py`)

Before building `v3.0`, we queried the MediaWiki API across all 8 Indian-language Wikisources to test whether full native-script Complete Works corpora existed in the public domain:

| Language | Wikisource Domain | Search Hits | Notable Holdings Observed | Complete 9-Vol Edition? |
| :--- | :--- | :---: | :--- | :---: |
| **English** *(baseline)* | `en.wikisource.org` | **1,367 pages** | Full Volumes 1–9 (**1,289 docs · 17,396 paras · 1.47M words**) | **Yes (100%)** |
| **Bengali (`bn`)** | `bn.wikisource.org` | 158 | Early standalone books (*বীরবাণী ১৯০৫*, *পওহারী বাবা ১৯০৯*) | Partial only |
| **Tamil (`ta`)** | `ta.wikisource.org` | 95 | Mostly encyclopedia & anthology mentions | No |
| **Gujarati (`gu`)** | `gu.wikisource.org` | 76 | Individual Chicago lectures & short essays | Partial only |
| **Marathi (`mr`)** | `mr.wikisource.org` | 72 | Partial Volume 1 (*समग्र ग्रंथ प्रथम खंड*) | Partial only |
| **Telugu (`te`)** | `te.wikisource.org` | 69 | Partial essays & third-party mentions | No |
| **Hindi (`hi`)** | `hi.wikisource.org` | 53 | Partial *विवेकानंद ग्रंथावली: ज्ञान-योग* | Partial only |
| **Kannada (`kn`)** | `kn.wikisource.org` | 37 | Mysore University Encyclopedia entries | No |
| **Malayalam (`ml`)** | `ml.wikisource.org` | 4 | Minimal mentions | No |

> **Key Architectural Proof:** Because 95%+ of the Complete Works are absent from Indian-language Wikisources, **cross-lingual verification anchored to the complete 9-volume English canonical corpus (`corpus.db`)** is currently the *only* rigorous way to offer full-corpus quote fact-checking and citation-verified scholarship across all 8 major Indian languages.

---

### `Vivekananda-Bench-Indic` (Mode 4, N = 320 = 40 × 8 Indian Languages) — 5-Model Ablation

Generated **320 / 320 (100.0% pass rate)** held-out `benchmark_indic` rows (24 noisy-retrieval Q&As + 8 authentic quote checks + 8 WhatsApp traps per language) + **681** strictly document-disjoint `indic_sft_verified` training rows (**0 doc overlap**; **\$1.59** generation spend).

| Model | Strict Pass | Script Adherence | Gold Recall | Verbatim OK | Distractor-Free | Trap Acc | Avg Reward |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Inkling-2-Mini` (26B looped) | 72.8% | 91.9% | 87.5% | **91.6%** | 73.4% | **93.8%** | 0.9122 |
| `v2.1` English LoRA *(cross-lingual drift)* | 59.1% | 73.4% | 87.1% | 89.1% | **75.6%** | 56.3% | 0.5105 |
| **`v3.0` Indic SFT+RL LoRA *(published)*** | 68.8% | **94.1%** | **90.2%** | 90.3% | 71.9% | 32.8% | 0.7716 |
| `v3.1` Indic LoRA *(4× trap upsampling)* | 64.7% | 85.6% | 78.1% | 84.7% | 65.6% | 42.2% | 0.6462 |
| Base `Inkling-2-Small` (594B MoE) | **74.1%** | 91.9% | 88.3% | 90.9% | **75.6%** | 92.2% | **0.9369** |

#### Per-Language Strict Pass (`Script Adherence`) Breakdown (N = 40 / language)

| Language | Base Mini (26B) | `v2.1` English LoRA | **`v3.0` Indic LoRA** | `v3.1` Trap-Balanced | Base Small (594B) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hindi (हिन्दी)** | 72.5% (92%) | 65.0% (80%) | 77.5% (**98%**) | 67.5% (95%) | **85.0%** (100%) |
| **Bengali (বাংলা)** | 67.5% (90%) | 60.0% (80%) | **72.5%** (92%) | **77.5%** (90%) | 65.0% (95%) |
| **Tamil (தமிழ்)** | 70.0% (90%) | 67.5% (88%) | 70.0% (92%) | 50.0% (78%) | **77.5%** (95%) |
| **Telugu (తెలుగు)** | **77.5%** (95%) | 42.5% (52%) | 60.0% (85%) | 45.0% (65%) | 62.5% (90%) |
| **Kannada (ಕನ್ನಡ)** | 65.0% (90%) | 60.0% (78%) | 62.5% (**95%**) | 52.5% (78%) | **77.5%** (90%) |
| **Malayalam (മലയാളം)** | **80.0%** (90%) | 50.0% (60%) | 75.0% (**98%**) | 77.5% (92%) | **80.0%** (88%) |
| **Marathi (मराठी)** | **72.5%** (90%) | 70.0% (85%) | 65.0% (**98%**) | 70.0% (92%) | **72.5%** (92%) |
| **Gujarati (ગુજરાતી)** | **77.5%** (98%) | 57.5% (65%) | 67.5% (95%) | **77.5%** (95%) | 72.5% (85%) |

---

### Phase 1 & Phase 2 Field Gotchas Caught & Fixed (#7–#10)

7. **Vercel CLI 68 Native FastAPI Rewrite Trap (`404 {"detail":"Not Found"}`):**
   - *Symptom:* Vercel CLI 68 auto-detected `app/server.py` as a native FastAPI backend, so our legacy `/(.*) -> /api/index` rewrite forwarded every path to an unregistered `/api/index` route.
   - *Fix:* Removed `rewrites` from `vercel.json`, declared `[tool.vercel] entrypoint = "app.server:app"` in `pyproject.toml`, opened SQLite in immutable read-only URI mode (`mode=ro&immutable=1`), and added `scripts/fetch_assets.py` to pull compressed `corpus.db.gz` + `concept_graph.json.gz` from HF in `<1s` during builds.
8. **Cross-Lingual Verifier False Positives on Translated Prose Quotes:**
   - *Symptom:* `CorpusVerifier.audit_row()` audits every `>= 5`-word double-quoted span in `answer` against English paragraph text—which would falsely reject translated Indic prose quotes.
   - *Fix:* Kept `src/verifier.py` bit-for-bit untouched for English, and added `audit_multilingual_answer()` in `app/server.py` plus prompt rules instructing Indic prose to cite `[CW-...]` inline while keeping 100% verbatim English substrings strictly inside `citations[]`.
9. **Catastrophic Cross-Lingual Drift in Monolingual LoRA (`v2.1`):**
   - *Finding:* Evaluating our English-only `v2.1` LoRA on `Vivekananda-Bench-Indic` caused **-18.4 pts** script adherence collapse (`91.9% → 73.4%`, plunging to `52%` in Telugu and `60%` in Malayalam) and **-37.5 pts** trap accuracy collapse (`93.8% → 56.3%`). Training 8-language `v3.0` LoRA recovered **+20.6 pts** script adherence to **94.1% (#1 overall)** and **90.2% gold recall (#1 overall)**, outright beating 594B `Inkling-2-Small` on Bengali (`72.5%` vs `65.0%`).
10. **Affirmative-Citation Prior & Trap-Oversampling Trade-off (`v3.0` vs. `v3.1`):**
    - *Finding:* Purging 189 overlapping gold docs guaranteed `0%` train/test document leakage but left only 57 unique trap rows (`8.3%`) in `indic_sft_verified`, causing `v3.0` trap accuracy to drop to `32.8%`. Simply repeating those 57 traps 4× in `v3.1` lifted trap accuracy (`32.8% → 42.2%`) and Bengali (`77.5%`) / Gujarati (`77.5%`), but repetition slightly degraded Q&A gold recall (`90.2% → 78.1%`). Lesson: high zero-shot trap rejection under SFT requires **hundreds of diverse unique multilingual trap rows**, not upsampling a small trap set.

---

### Updated Grand Total Spend Ledger (`v1.0`–`v3.1`)

| Phase / Stage | API Calls | Prompt / Cached / Comp / Train Tokens | Spend |
| :--- | :---: | :---: | :---: |
| **v1.0 + v2.0 + v2.1 (Passes 0–6 + Hard Mode)** | 10,786 | 12.1M / 2.8M / 10.9M / 11.1M | **\$19.40** |
| **v3.0 Indic Dataset (`681 train + 320 bench`)** | 1,534 | 0.86M / 0.29M / 1.41M / 0 | **\$1.59** |
| **v3.0 Indic LoRA SFT+RL + 4-Way Eval (1,280 runs)** | 1,405 | 2.20M / 0.32M / 1.27M / 3.82M | **\$4.00** |
| **v3.1 Trap-Balanced Ablation + Eval (320 runs)** | 430 | 0.78M / 0.08M / 0.59M / 3.11M | **\$2.73** |
| **Grand Total (`v1.0`–`v3.1`)** | **14,155** | **15.94M / 3.45M / 14.13M / 18.01M** | **\$27.72** |

---

## 8. Part III — Public Open-Source Release, Published X Article (Part 1), Scope Guard & Jan 12 Roadmap (`Dec 5 – Dec 20, 2026`)

- **App Retrieval, Localization & Repo Hygiene (`2026-12-05` – `2026-12-08`):**
  - Added unified epistle-aware cross-lingual query planner (`plan_qa_retrieval()` in `app/server.py`, commit `c190242`) with zero-hallucination fallback, negation preservation, and 1890s vocabulary expansion, plus workspace reset on language switch.
  - Localized all 15 Explorer theme names across all 9 language bundles (`app/static/locales/*.json`, commit `5da4c34`), documented all 4 models & clarified Vivekananda-specific LoRA labels in the 9-language User Guide (`49519f6`), refreshed `USER_GUIDE.md` to `v3.0` (`be0c317`), and replaced external `shields.io` badges with self-hosted local SVGs under `docs/badges/` (`54fa86a`).
- **Public GitHub Release (`2026-12-10`):** Flipped repository visibility to **Public** and renamed to [github.com/Laksh-star/swami-vivekananda-archive](https://github.com/Laksh-star/swami-vivekananda-archive) after verifying zero secrets in tracked files.
- **Published Part 1 X Article (`2026-12-10`):**
  - **Live URL:** https://x.com/LakshOnline/status/2131046691138830481 (*"From Raw Text to Multilingual LoRAs: What \$27.72 on Tinker Taught Me"* — `v3_1_final`, 2,935 words, cover + 8 inline visuals, 3 native code blocks, 19 hyperlinks, verified against raw repo JSONs and `cost_ledger.jsonl`).
  - **Organic Pre-Launch HF Traction (Dec 9 API check):** `200+` last-month downloads across the three repos (`135` dataset, `40` English LoRA, `26` Indic LoRA).
- **3-Layer Scope & Homonym/Anachronism Abstention Guard (`2026-12-20`, commit `57d7034`):**
  - **Field Gotcha #11 — FTS5 Homonym Poisoning on Out-of-Scope Prompts:** Asking *"What are the tips for an e-commerce shopper"* matched the homonym `"tips"` (`"tips of my ears or nose"`, a guard's `"tip"`) in FTS5 and produced fabricated advice with a green `✓ LIVE VERIFIER PASSED` badge.
  - **3-Layer Allow-by-Default Fix:** Added hard domain-marker bypass (`has_archive_domain_marker()`), allow-by-default scope & post-1902 anachronism detection in `plan_qa_retrieval()`, `"supported": true | false` post-retrieval grounding abstention in `QA_SYSTEM_PROMPT`, automatic 594B anti-lazy-refusal / anti-hallucination double-check, and a warm-amber `OUTSIDE ARCHIVE SCOPE` / `NOT COVERED IN THE COMPLETE WORKS` UI banner across all 9 languages.
  - **Live Verification:** Passed **10/10** on the regression suite (`6/6` genuine/implicit/multilingual questions verified 100% verbatim; `4/4` off-topic/anachronism traps cleanly abstained with `0` citations) and verified live on `swami-vivekananda-archive.vercel.app` (`"What are the tips for an e-commerce shopper"` → `out_of_scope`, `3.3s`, `0` citations; `"How to conquer fear and build inner strength?"` → `verified`, `6.3s`, 2 verbatim citations `CW-V3-026-P0015`, `CW-V6-147-P0032`).

#### 6. Live Vercel Verification — Implicit Question Passes 100% Verbatim After Scope Guard Rollout (`57d7034`)
![Swami Vivekananda Archive live verification showing implicit fear and strength question passing 100 percent verbatim after scope guard rollout](docs/screenshots/10_live_vercel_scope_guard_verified.png)

- **Distribution Strategy (`Dec 11 – Jan 12, 2027`):** Opened `swami-vivekananda-archive.vercel.app` as an early public preview ahead of Swami Vivekananda's birthday (Jan 12, 2027); running a 6-post visual satellite loop to gather real reader feedback while building **Phase 2: Audio** for the Part 2 launch on January 12.
