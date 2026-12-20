# User Guide — Swami Vivekananda Archive, Dataset (`v3.0`) & LoRAs

This guide covers how to use the **Swami Vivekananda Archive** 9-language web application, interpret verification badges and canonical IDs, load all **8 configs** of the `v3.0` Hugging Face dataset in Python, and call or self-host the trained **English (`v2.1`)** and **Multilingual (`v3.0`)** `Inkling-2-Mini` Vivekananda LoRA adapters.

---

## 1. Using the Web App (Live on Vercel or Locally)

### Live 9-Language Web App
Open **https://swami-vivekananda-archive.vercel.app** directly in any browser—or share a direct deep link in any supported language:

- **English:** https://swami-vivekananda-archive.vercel.app
- **हिन्दी (Hindi):** https://swami-vivekananda-archive.vercel.app/?lang=hi
- **বাংলা (Bengali):** https://swami-vivekananda-archive.vercel.app/?lang=bn
- **தமிழ் (Tamil):** https://swami-vivekananda-archive.vercel.app/?lang=ta
- **తెలుగు (Telugu):** https://swami-vivekananda-archive.vercel.app/?lang=te
- **ಕನ್ನಡ (Kannada):** https://swami-vivekananda-archive.vercel.app/?lang=kn
- **മലയാളം (Malayalam):** https://swami-vivekananda-archive.vercel.app/?lang=ml
- **मराठी (Marathi):** https://swami-vivekananda-archive.vercel.app/?lang=mr
- **ગુજરાતી (Gujarati):** https://swami-vivekananda-archive.vercel.app/?lang=gu

Switching languages via the top-right **`🌐`** picker updates the entire UI, sample chips, and Explorer themes, clears previous-language inputs/results cleanly, and aligns the default Q&A model transparently.

### Running Locally
From the repository root (`swami-vivekananda-archive`):

```bash
.venv/bin/uvicorn server:app --app-dir app --host 127.0.0.1 --port 8787
```

Then open **http://127.0.0.1:8787** in your browser.

---

### Tab 1 — Quote Fact-Checker (English & 8 Indian Languages)
Verify whether any quote attributed to Swami Vivekananda actually appears in *The Complete Works* (Volumes 1–9, 17,396 paragraphs):
1. Paste any quote in **English or any of the 8 supported Indian languages** (or click one of the 4 localized starter chips: 2 authentic quotes + 2 notorious WhatsApp/internet misattributions).
2. Click **Verify Quote**:
   - **English Quotes (~30–70 ms, \$0 local SQLite FTS5 + exact-substring check):**
     - **Green (`✓ VERIFIED VERBATIM IN THE COMPLETE WORKS`):** Shows every matching Volume, Lecture/Letter title, `[CW-...]` citation chip, and the exact matching span highlighted in warm gold.
     - **Red (`✗ NOT FOUND VERBATIM IN THE COMPLETE WORKS`):** Confirms zero verbatim match across all 9 volumes and displays the 3 closest authentic passages via BM25 so you can see what Vivekananda actually wrote on that topic.
   - **Indian-Language Quotes (Cross-Lingual Verification):** Auto-detects the Indic script, bridges the quote transparently into English (*Canonical English Bridge*), searches all 17,396 canonical paragraphs, and honestly labels the result as **`✓ AUTHENTIC TEACHING — VERIFIED CANONICAL SOURCE FOUND`** or **`✗ NOT FOUND VERBATIM IN THE COMPLETE WORKS`**, accompanied by a comparison in your language and clickable canonical English `[CW-...]` passages.
3. Optional (for English quotes): Check **"Also ask Tinker AI to compare & contextualize"** for a short, verifier-audited scholarly comparison.

---

### Tab 2 — Cross-Volume Scholar Q&A (Live Verifier-Audited)
Ask nuanced philosophical, historical, or epistolary questions across all 9 volumes in English or any of the 8 Indian languages:
1. Type a question (or pick a localized starter question), choose a model, and optionally restrict to a single Volume (1–9) or search **All 9 Volumes**.
2. Click **Ask & Verify**:
   - A unified **scholarly retrieval planner** cleans typos, translates Indian-language queries faithfully while preserving negation/intent, detects section intent (e.g., *"in his letters"* / *"ఉత్తరాలలో"* → boosts `epistle` passages), and expands modern phrasing into 19th-century Vivekananda vocabulary so English and Indian-language queries pull the same canonical sources.
   - The selected model generates a grounded answer in your language, and our deterministic verifier audits every inline `[CW-...]` ID and canonical English quote before display—with an automatic **zero-hallucination fallback** to `Inkling-2-Small (594B)` if a 26B LoRA fails verbatim verification.
   - Look at the top audit banner (`✓ LIVE VERIFIER PASSED — 100% VERBATIM CITATIONS`) and each citation's individual `Verbatim ✓` badge.
   - **Archive Scope & Grounding Guard:** Questions unrelated to Swami Vivekananda's Complete Works (or post-1902 modern topics like e-commerce or cryptocurrency) display a neutral amber banner (`ℹ OUTSIDE ARCHIVE SCOPE` or `ℹ NOT COVERED IN THE COMPLETE WORKS`) with zero fabricated citations, while genuine implicit philosophical questions remain allowed by default.
3. **Click any gold `[CW-V#-###-P####]` chip** anywhere in the app (including the hero quote) to open the slide-over **Source Passage Drawer**, displaying the preceding paragraph, highlighted canonical English paragraph, following paragraph, and a **one-click Translate Passage** button for any of the 8 Indian languages.

#### Choosing a Model in Tab 2
*(Both custom LoRA adapters below are trained **exclusively** on Swami Vivekananda's 9-volume Complete Works.)*

| Option | Best For |
| :--- | :--- |
| **`Vivekananda v2.1 English LoRA (26B · SFT+RL)`** *(Default for English)* | Fast (~5–7s), trained purely on Swami Vivekananda's Complete Works (10-distractor noisy retrieval & quote honesty via Tinker SFT + `StableReinforce` RL). |
| **`Vivekananda v3.0 Multilingual LoRA (26B · 8 Indian Languages)`** | Custom cross-lingual Swami Vivekananda adapter trained across Hindi, Bengali, Tamil, Telugu, Kannada, Malayalam, Marathi & Gujarati (`#1` `94.1%` script adherence & `#1` `90.2%` gold recall on `Vivekananda-Bench-Indic`). |
| **`Inkling-2-Small (594B MoE)`** *(Default for Indian Languages)* | Frontier open-weight model automatically selected for Indian-language Q&A, passage translation, and zero-hallucination fallback whenever a 26B LoRA fails verbatim verification. |
| **`Inkling-2-Mini Base (Free Tier)`** | \$0 rate-limited experimentation (`:peft:65536:free`). |

---

### Tab 3 — 9-Volume & Sanskrit Explorer
- **15 Localized Themes:** Browse curated cross-volume anchor passages (displayed in your selected language across all 9 languages—e.g., *Maya, Atman & Brahman*, *Karma Yoga & Action*, *Personal Letters, Organization & Mission*, *Science, Reason & Religion*).
- **Sanskrit Terms:** Toggle to **Sanskrit Terms** to inspect how Vivekananda uses 80+ multi-document Vedanta terms (*maya*, *atman*, *prana*, *brahman*, *samskara*, *bhakti*, etc.) with usage notes.
- **Full-Text Search (English & Indian Scripts):** Search all 17,396 canonical paragraphs in English or Indian scripts (non-English queries are bridged transparently to English FTS5 keywords).

### Tab 4 — User Guide & Help
Quick-reference help tab built directly into the web app across all 9 languages (also reachable via the **? User Guide** button in the top header).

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
- **19th-Century British Spelling:** The Complete Works use original spellings (*realisation*, *centre*, *travelling*, *colour*). If a genuine English quote fails on one word, try a distinctive 6–10 word core substring.
- **Ellipses Supported:** Use `...` to match non-contiguous phrases in order within the same paragraph.
- **Scope of Truth:** *Not Found* means no verbatim match in the 9-volume English Wikisource edition—it may still be a loose paraphrase or modern WhatsApp misattribution.

---

## 3. Using the `v3.0` Hugging Face Dataset in Python

```python
from datasets import load_dataset

# All 8 configs available under Laksh99/vivekananda-complete-works-verified (v3.0):
corpus      = load_dataset("Laksh99/vivekananda-complete-works-verified", "corpus", split="train")
sft_en      = load_dataset("Laksh99/vivekananda-complete-works-verified", "sft_verified", split="train")
dpo_en      = load_dataset("Laksh99/vivekananda-complete-works-verified", "dpo_pairs", split="train")
sft_indic   = load_dataset("Laksh99/vivekananda-complete-works-verified", "indic_sft_verified", split="train")

# 4-mode Vivekananda-Bench (English Modes 1–3 + 8-Language Indic Mode 4):
b_oracle    = load_dataset("Laksh99/vivekananda-complete-works-verified", "benchmark", split="test")
b_noisy     = load_dataset("Laksh99/vivekananda-complete-works-verified", "benchmark_noisy_retrieval", split="test")
b_closed    = load_dataset("Laksh99/vivekananda-complete-works-verified", "benchmark_closed_book", split="test")
b_indic     = load_dataset("Laksh99/vivekananda-complete-works-verified", "benchmark_indic", split="test")
```

---

## 4. Calling the Trained Vivekananda LoRA Adapters

### Option A — Live via Tinker OpenAI-Compatible API (Zero Hosting)
```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1",
    api_key=os.environ["TINKER_API_KEY"],
)

# Choose either the v2.1 English LoRA or the v3.0 8-Language Indic LoRA:
V2_1_ENGLISH_LORA = "tinker://e479b49e-662f-511a-bd22-0f737a93bc32:train:0/sampler_weights/vivekananda_v2_1_rl_final"
V3_0_INDIC_LORA   = "tinker://fd1f43c2-93e4-5694-89ea-c643cd12b56b:train:0/sampler_weights/vivekananda_v3_indic_rl_final"

resp = client.chat.completions.create(
    model=V2_1_ENGLISH_LORA,
    messages=[{"role": "user", "content": "Explain Vivekananda's distinction between Karma Yoga and non-attachment."}],
    reasoning_effort="low",
)
print(resp.choices[0].message.content)
```

### Option B — Self-Host Locally (Apache 2.0 PEFT Adapters)
Download either 1.48 GB PEFT adapter (`adapter_config.json` + `adapter_model.safetensors`) and load it on top of `thinkingmachines/Inkling-2-Mini` via vLLM / SGLang / PEFT on a 32GB Mac or single GPU:
- **v2.0 English Hard-Mode LoRA:** [Laksh99/inkling-2-mini-vivekananda-v2-lora](https://huggingface.co/Laksh99/inkling-2-mini-vivekananda-v2-lora)
- **v3.0 8-Language Multilingual LoRA:** [Laksh99/inkling-2-mini-vivekananda-v3-indic-lora](https://huggingface.co/Laksh99/inkling-2-mini-vivekananda-v3-indic-lora)
