# System Architecture — Verified Vivekananda Pipeline & Study App

This document describes the end-to-end architecture of both the **offline Tinker dataset/RL factory** (`src/`) and the **online Study App & Quote Fact-Checker** (`app/`).

---

## 1. End-to-End Pipeline Architecture

```mermaid
flowchart TD
    subgraph P0["Pass 0 · Canonical Ingestion & Verifier (Local CPU)"]
        WS["English Wikisource MediaWiki API<br/>(Batch prop=revisions · 50 pages/call · 1,367 pages)"] --> BC["build_corpus.py<br/>Nested {{template}} stripper + IAST preservation"]
        BC --> CAN["Canonical Corpus<br/>1,289 docs · 17,396 paras · 1.47M words<br/>IDs: CW-V1-001-P0001 … CW-V9-255-P####"]
        CAN --> DB[("SQLite corpus.db<br/>paragraphs table + FTS5 unicode61 index")]
    end

    subgraph GEN["Passes 1–4 · Multi-Model Verified Dataset Factory (Tinker API)"]
        DB --> P1["Pass 1 · $0 Free-Tier Smoke Test<br/>Inkling-2-Mini:peft:65536:free"]
        P1 --> P2["Pass 2 · Full-Corpus Indexing<br/>Inkling-2-Small (594B) → 15 themes + 317 Sanskrit terms"]
        P2 --> P3["Pass 3 · Multi-Model Generation<br/>Inkling-2-Small (70%) + gpt-oss-120b (30%)"]
        P3 --> VER{"CorpusVerifier<br/>(Deterministic Substring + ID Audit)"}
        VER -- "Pass (97.8%)" --> DEDUP["MinHash LSH Dedup<br/>3,604 Verified Rows"]
        VER -- "Fail (1 retry)" --> REJ["rejected_candidates.jsonl<br/>(Natural Hard Negatives)"]
        DEDUP --> P4["Pass 4 · task_id Leak-Free Split + DPO Mining<br/>2,526 sft_verified · 500 Bench · 1,172 DPO pairs"]
        REJ --> P4
    end

    subgraph RL["Pass 5 & v2 Hard Mode · LoRA SFT + Live Verifier RL (Tinker SDK)"]
        P4 --> V2B["v2_build_hard_bench.py<br/>10-Distractor FTS5 Haystacks + Closed-Book Views"]
        V2B --> SFT["Stage A · LoRA SFT (rank=32)<br/>Inkling-2-Mini · tml_v0 · cosine LR 5.4e-4"]
        SFT --> STRL["Stage B · Live StableReinforce RL<br/>record_stability_info=True + Datum.with_provenance<br/>Rewarded directly by CorpusVerifier"]
        STRL --> EXP["save_weights_for_sampler() +<br/>save_weights_external() → 1.48 GB PEFT Safetensors"]
    end

    subgraph PUB["Pass 6 · Distribution & Live App"]
        P4 --> PQ["pass6_package.py → 6 zstd Parquet Splits"]
        V2B --> PQ
        PQ --> HFDS["Hugging Face Dataset v2.0<br/>Laksh99/vivekananda-complete-works-verified"]
        EXP --> HFMD["Hugging Face Model v2.0<br/>Laksh99/inkling-2-mini-vivekananda-v2-lora"]
        DB --> APP["FastAPI Study App & Quote Fact-Checker<br/>(http://127.0.0.1:8787)"]
        EXP --> APP
    end
```

---

## 2. Study App Runtime Architecture (`app/server.py` + `app/static/index.html`)

```mermaid
sequenceDiagram
    participant U as Browser UI (index.html)
    participant API as FastAPI (app/server.py)
    participant DB as SQLite FTS5 (corpus.db)
    participant V as CorpusVerifier (src/verifier.py)
    participant T as Tinker OpenAI-Compat API (v2.1 LoRA)

    Note over U,DB: Flow A — Instant Quote Fact-Checker (~30–70 ms, $0)
    U->>API: POST /api/factcheck {quote, with_ai_analysis}
    API->>V: find_quote_anywhere(quote)
    V->>DB: FTS5 prefilter + normalized substring verification
    DB-->>V: Exact paragraph IDs (or empty)
    API->>DB: BM25 closest authentic passages (top 3)
    opt with_ai_analysis == true
        API->>T: Scholarly contrast grounded on retrieved passages
        T-->>API: JSON {analysis, citations}
        API->>V: Audit every contrasting citation verbatim
    end
    API-->>U: Verdict (verified / not_found) + highlighted passages

    Note over U,T: Flow B — Cross-Volume Scholar Q&A (~6–8 s)
    U->>API: POST /api/ask {question, model_key, volume}
    API->>DB: Cross-volume balanced FTS5 BM25 (top 10 passages)
    API->>T: Chat completions (v2.1 Inkling-2-Mini LoRA or 594B)
    T-->>API: JSON {answer, citations}
    API->>V: audit_row() on all inline [CW-...] IDs & quotes
    API-->>U: Audited answer + Verbatim ✓ badges + clickable IDs
    U->>API: GET /api/paragraph/CW-V2-007-P0003?window=1
    API->>DB: Fetch P-1, P, P+1
    API-->>U: Slide-over Source Passage Drawer
```

---

## 3. Core Design Components

### 3.1 Canonical Addressing & Normalization
- Every paragraph receives an immutable ID `CW-V{vol}-{doc_idx:03d}-P{para_idx:04d}` sorted deterministically by `(volume, wikisource_title)`.
- `src/build_corpus.py` resolves nested `{{...}}` MediaWiki templates iteratively (up to 12 passes) while preserving IAST Sanskrit diacritics (`ā ī ū ṛ ṅ ñ ṭ ḍ ṇ ś ṣ ṃ ḥ`) in Unicode NFC form and verifying `leftover_wiki_templates == 0`.

### 3.2 Deterministic Exact-Quote Verifier (`src/verifier.py`)
- Backed by a local SQLite database (`data/canonical/corpus.db`) with a `paragraphs` primary-key table and a `paragraphs_fts` (`unicode61`) virtual table.
- Uses `threading.local()` per-thread SQLite connections for lock-free 24-worker concurrency.
- Matching pipeline (`match_quote_in_text`):
  1. Splits quote on ellipsis (`...` / `…`) and verifies all segments appear **in order** inside the target paragraph.
  2. Primary check: NFKC lowercase + unified smart quotes/dashes + whitespace collapse (preserving diacritics).
  3. Secondary fallback: NFD diacritic-folded exact substring match (e.g., matching `Maya` against `Māyā`).
- `audit_row()` checks:
  - Every structured `citations[].paragraph_id` and every inline `[CW-...]` tag exists in `corpus.db`.
  - Every structured quote and every balanced inline double-quoted span (`>= 5` words) appears verbatim in its cited paragraph.
  - Cross-volume rows cite at least 2 distinct volumes.
  - Unverified-quote traps both contain explicit abstention phrasing AND do not match verbatim anywhere in all 17,396 paragraphs.

### 3.3 Budget Safety & Resumability (`src/tinker_client.py`)
- Every paid Tinker pass passes through a thread-safe `CostTracker` writing per-call token usage (`prompt_tokens`, `cached_tokens`, `completion_tokens`, `train_tokens`, `cost_usd`) to `data/passes/cost_ledger.jsonl`.
- Enforces a hard `--max-budget-usd` circuit breaker (`BudgetExceededError`) and supports resumable JSONL / `done_tasks.txt` checkpoints.
- Explicitly sets `reasoning_effort="low"` + generous `max_tokens` for reasoning models (`Inkling-2`, `gpt-oss`) to avoid empty `message.content` caused by reasoning-token saturation.

### 3.4 Tinker SDK v0.41 LoRA SFT + `StableReinforce` RL (`src/pass5_train_eval.py`, `src/v2_train_eval.py`)
- **Tokenizer & Renderer:** Uses `tinker_cookbook.tokenizer_utils.get_tokenizer("thinkingmachines/Inkling-2-Mini")` and `tml_v0` renderer (`hyperparam_utils.get_lr` = `5.4e-4`).
- **Live RL Provenance Contract:**
  - Sampling client created via `tc.save_weights_and_get_sampling_client(record_stability_info=True)`.
  - Each RL `Datum` carries `loss_fn_inputs = {"target_tokens", "logprobs", "advantages"}` (no `mask` key; observation tokens have `advantage = 0.0`) plus `Datum.with_provenance(model_input=..., loss_fn_inputs=...)` referencing `seq.sequence_id`.
  - Group-centered advantages (`r_i - mean(r)`) across `G = 4` rollouts per prompt, skipping zero-variance groups.
- **Weight Persistence:**
  - `save_state()` → resumable training state (`weights/`).
  - `save_weights_for_sampler()` → instant OpenAI-compatible serving on Tinker (`sampler_weights/`).
  - `save_weights_external()` → downloadable standard PEFT archive (`adapter_config.json` + `adapter_model.safetensors`, 1.48 GB) published to Hugging Face.

### 3.5 Key Empirical Insight — Forced-Quotation Hallucination
Training closed-book SFT with gold verbatim quotes from unseen paragraphs (`v2`) boosted closed-book Volume Recall (`19.0% → 30.0%`) but taught the model to fabricate quote spans from memory (`zero_fabricated_quotes` fell `97.2% → 17.6%`). Stripping forced verbatim quotes from closed-book SFT targets (`v2.1`) recovered **+72.0 pts** in quote honesty (`89.6%`) while keeping **+10.0 pts** in Volume Recall (`29.0%`), separating **retrieval-grounded verbatim quotation** cleanly from **closed-book recall & abstention**.
