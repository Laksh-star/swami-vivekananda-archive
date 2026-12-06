# User Guide — Swami Vivekananda Archive, Dataset & LoRA

This guide covers how to use the **Swami Vivekananda Archive** web application, interpret verification badges and canonical IDs, load the Hugging Face dataset in Python, and call or self-host the trained `Inkling-2-Mini` LoRA adapter.

---

## 1. Running the Study App & Quote Fact-Checker

Start the local FastAPI server from the project root:

```bash
.venv/bin/uvicorn server:app --app-dir app --host 127.0.0.1 --port 8787
```

Then open **http://127.0.0.1:8787** in your browser.

### Tab 1 — Quote Fact-Checker
Verify whether any quote attributed to Swami Vivekananda actually appears verbatim in *The Complete Works* (Volumes 1–9, 17,396 paragraphs):
1. Paste any quote (`>= 10` characters) or click one of the 4 starter chips (2 authentic quotes + 2 notorious viral misattributions).
2. Click **Verify Quote** (~30–70 ms, \$0 local SQLite FTS5 + exact-substring check):
   - **Green (`VERIFIED VERBATIM IN THE COMPLETE WORKS`):** Shows every matching Volume, Lecture/Letter title, `[CW-...]` citation chip, and the exact matching span highlighted in warm gold.
   - **Red (`NOT FOUND VERBATIM IN THE COMPLETE WORKS`):** Confirms zero verbatim match across all 9 volumes and displays the 3 closest authentic passages via BM25 so you can see what Vivekananda actually wrote on that topic.
3. Optional: Check **"Also ask Tinker v2.1 LoRA to compare & contextualize"** for a short, verifier-audited scholarly comparison.

### Tab 2 — Cross-Volume Scholar Q&A
Ask nuanced philosophical, historical, or comparative questions across all 9 volumes:
1. Type a question (or pick a starter question), choose a model, and optionally restrict to a single Volume (1–9) or search **All 9 Volumes**.
2. Click **Ask & Verify**:
   - The backend retrieves up to 10 diverse passages spanning multiple volumes, calls the selected Tinker model, and runs the deterministic `CorpusVerifier` on every inline `[CW-...]` ID and direct quotation before displaying.
   - Look at the top audit banner (`LIVE VERIFIER PASSED — 100% VERBATIM CITATIONS`) and each citation's individual `Verbatim ✓` badge.
3. **Click any gold `[CW-V#-###-P####]` chip** in the prose or citations list to open the slide-over **Source Passage Drawer**, which shows the preceding paragraph, the highlighted canonical paragraph, and the following paragraph.

#### Choosing a Model in Tab 2
*(Both custom LoRA adapters below are trained **exclusively** on Swami Vivekananda's 9-volume Complete Works.)*

| Option | Best For |
| :--- | :--- |
| **`Vivekananda v2.1 English LoRA (26B)`** *(Default for English)* | Fastest (~5–7s), trained purely on Swami Vivekananda's Complete Works (10-distractor noisy retrieval & quote honesty via Tinker SFT + `StableReinforce` RL). |
| **`Vivekananda v3.0 Multilingual LoRA (26B · 8 Indian Languages)`** | Custom cross-lingual Swami Vivekananda adapter trained across Hindi, Bengali, Tamil, Telugu, Kannada, Malayalam, Marathi & Gujarati (#1 `94.1%` script adherence & #1 `90.2%` gold recall on `Vivekananda-Bench-Indic`). |
| **`Inkling-2-Small (594B MoE)`** *(Default for Indian Languages)* | Frontier open-weight model automatically selected for Indian-language Q&A, passage translation, and zero-hallucination fallback whenever a 26B LoRA fails verbatim verification. |
| **`Inkling-2-Mini Base (Free Tier)`** | \$0 rate-limited experimentation (`:peft:65536:free`). |

### Tab 3 — 9-Volume & Sanskrit Explorer
- **15 Themes:** Browse curated cross-volume anchor passages (e.g., *Advaita Vedanta & Non-Dualism*, *Karma Yoga & Action*, *Science, Reason & Religion*, *Social Reform, Caste & Women*).
- **Sanskrit Terms:** Toggle to **Sanskrit Terms** to inspect how Vivekananda uses 80+ multi-document terms (*maya*, *atman*, *prana*, *brahman*, *samskara*, *bhakti*, etc.) with usage notes.
- **Full-Text Search:** Search all 17,396 paragraphs by keyword or phrase (press Enter or click **Search Corpus**).

### Tab 4 — User Guide & Help
Quick-reference help tab built directly into the web app (also reachable via the **? User Guide** button in the top header).

---

## 2. Reading Canonical Citation IDs

Every paragraph has a stable identifier:

```text
CW-V2-051-P0008
│  │  │   └── Paragraph 8 within the document
│  │  └────── Document 51 within Volume 2
│  └───────── Volume 2 (of Volumes 1–9)
└──────────── Complete Works of Swami Vivekananda
```

### Search & Fact-Checking Tips
- **19th-Century British Spelling:** The Complete Works use original spellings (*realisation*, *centre*, *travelling*, *colour*). If a genuine quote fails on one word, try a distinctive 6–10 word core substring.
- **Ellipses Supported:** Use `...` to match non-contiguous phrases in order within the same paragraph.
- **Scope:** *Not Found* means no verbatim match in the 9-volume English Wikisource edition—it may still be a loose paraphrase or modern misattribution.

---

## 3. Using the Hugging Face Dataset in Python

```python
from datasets import load_dataset

# All 6 configs available under Laksh99/vivekananda-complete-works-verified:
corpus = load_dataset("Laksh99/vivekananda-complete-works-verified", "corpus", split="train")
sft    = load_dataset("Laksh99/vivekananda-complete-works-verified", "sft_verified", split="train")
dpo    = load_dataset("Laksh99/vivekananda-complete-works-verified", "dpo_pairs", split="train")

# 3-mode Vivekananda-Bench (500 held-out questions each):
b_oracle = load_dataset("Laksh99/vivekananda-complete-works-verified", "benchmark", split="test")
b_noisy  = load_dataset("Laksh99/vivekananda-complete-works-verified", "benchmark_noisy_retrieval", split="test")
b_closed = load_dataset("Laksh99/vivekananda-complete-works-verified", "benchmark_closed_book", split="test")
```

---

## 4. Calling the Trained LoRA Adapter

### Option A — Live via Tinker OpenAI-Compatible API (Zero Hosting)
```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1",
    api_key=os.environ["TINKER_API_KEY"],
)

resp = client.chat.completions.create(
    model="tinker://e479b49e-662f-511a-bd22-0f737a93bc32:train:0/sampler_weights/vivekananda_v2_1_rl_final",
    messages=[{"role": "user", "content": "Explain Vivekananda's distinction between Karma Yoga and non-attachment."}],
    reasoning_effort="low",
)
print(resp.choices[0].message.content)
```

### Option B — Self-Host Locally (Apache 2.0 PEFT Adapter)
Download the 1.48 GB PEFT adapter (`adapter_config.json` + `adapter_model.safetensors`) from [Laksh99/inkling-2-mini-vivekananda-v2-lora](https://huggingface.co/Laksh99/inkling-2-mini-vivekananda-v2-lora) and load it on top of `thinkingmachines/Inkling-2-Mini` via vLLM / SGLang / PEFT on a 32GB Mac or single GPU.
