"""Verified Vivekananda — Study App & Quote Fact-Checker Backend (FastAPI).

Powered directly by:
  - data/canonical/corpus.db (17,396 canonical paragraphs, SQLite FTS5)
  - data/passes/pass2_index/concept_graph.json (15 themes, 317 Sanskrit terms)
  - src/verifier.py (deterministic verbatim-citation & anti-hallucination verifier)
  - Tinker OpenAI-compatible API (live v2.1 Inkling-2-Mini LoRA or Inkling-2-Small 594B)
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tinker_client import TINKER_BASE_URL, extract_json_payload  # noqa: E402
from verifier import (  # noqa: E402
    CITE_ID_RE,
    CorpusVerifier,
    match_quote_in_text,
    normalize_for_match,
    strip_diacritics,
)

load_dotenv(ROOT / ".env")

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
CONCEPT_GRAPH_PATH = ROOT / "data" / "passes" / "pass2_index" / "concept_graph.json"
MANIFEST_PATH = ROOT / "data" / "canonical" / "manifest.json"

DEFAULT_LORA_MODEL = "tinker://e479b49e-662f-511a-bd22-0f737a93bc32:train:0/sampler_weights/vivekananda_v2_1_rl_final"
AVAILABLE_MODELS = {
    "v2_1_lora": {
        "id": DEFAULT_LORA_MODEL,
        "label": "Inkling-2-Mini v2.1 LoRA (26B Looped · SFT+RL)",
    },
    "inkling_2_small": {
        "id": "thinkingmachines/Inkling-2-Small",
        "label": "Inkling-2-Small (594B MoE)",
    },
    "inkling_2_mini_free": {
        "id": "thinkingmachines/Inkling-2-Mini:peft:65536:free",
        "label": "Inkling-2-Mini Base (Free Tier)",
    },
}

STOPWORDS = {
    "what", "does", "swami", "vivekananda", "about", "with", "that", "this", "from", "have",
    "which", "their", "there", "these", "those", "between", "through", "where", "when", "whom",
    "explain", "contrast", "compare", "according", "complete", "works", "quote", "following",
    "whether", "verify", "written", "wrote", "said", "actually", "meaning", "concept", "passage",
    "into", "your", "yourself", "only", "will", "would", "could", "should", "they", "them", "been",
}

QA_SYSTEM_PROMPT = """You are a rigorous scholar of The Complete Works of Swami Vivekananda (9 volumes).
You are given retrieved canonical passages with IDs [CW-V#-###-P####]. Some passages may be distractors.
RULES:
1. Answer clearly and scholarly using ONLY the genuinely relevant passages. Ignore distractors. Never use generic self-help clichés.
2. Cite paragraph IDs inline in brackets, e.g. [CW-V2-014-P0008].
3. Every quote in "citations" and any direct quotation (>=5 words) in "answer" MUST be copied CHARACTER-FOR-CHARACTER VERBATIM from the exact cited paragraph.
4. If the passages do not contain enough evidence to answer, state that honestly.
Return ONLY valid JSON: {"answer": "...", "citations": [{"paragraph_id": "CW-...", "quote": "exact verbatim substring"}]}."""

FACTCHECK_AI_SYSTEM = """You are a textual scholar fact-checking a quote attributed to Swami Vivekananda against The Complete Works (9 volumes).
Our deterministic full-corpus search has ALREADY checked all 17,396 paragraphs and provided the exact verdict and closest authentic passages below.
Write a crisp 2-4 sentence scholarly comparison explaining:
- Whether the quote is verbatim authentic or NOT FOUND verbatim in the Complete Works (never contradict the deterministic search verdict).
- How the quote compares in wording or meaning to the closest authentic passages provided, citing exact [CW-...] IDs and verbatim substrings ONLY from the provided passages.
Return ONLY valid JSON: {"analysis": "...", "citations": [{"paragraph_id": "CW-...", "quote": "exact verbatim substring from provided passages"}]}."""

app = FastAPI(title="Swami Vivekananda Archive — Verified Complete Works & Quote Fact-Checker", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Invisible bot & spend guard (zero UX friction for normal readers)
AI_ENABLED = os.environ.get("AI_ENABLED", "true").lower() not in ("0", "false", "no")
MAX_AI_PER_IP_PER_HOUR = int(os.environ.get("MAX_AI_PER_IP_PER_HOUR", "30"))
MAX_PAID_AI_PER_DAY = int(os.environ.get("MAX_PAID_AI_PER_DAY", "500"))

_guard_lock = threading.Lock()
_ip_hits: dict[str, deque[float]] = defaultdict(deque)
_daily_paid_counter: dict[str, int] = {"day": "", "count": 0}


def check_ai_guard(request: Request, requested_model_key: str) -> str:
    """Enforce generous per-IP rate limit and silent daily paid fallback to $0 free tier."""
    if not AI_ENABLED:
        raise HTTPException(
            status_code=503,
            detail="AI analysis is temporarily paused. Local Quote Fact-Checking and the 9-Volume Explorer remain fully available.",
        )
    now = time.time()
    xff = request.headers.get("x-forwarded-for", "")
    client_ip = (xff.split(",")[0].strip() if xff else (request.client.host if request.client else "unknown"))
    today = time.strftime("%Y-%m-%d", time.gmtime(now))

    with _guard_lock:
        dq = _ip_hits[client_ip]
        cutoff = now - 3600.0
        while dq and dq[0] < cutoff:
            dq.popleft()
        if len(dq) >= MAX_AI_PER_IP_PER_HOUR:
            raise HTTPException(
                status_code=429,
                detail="Hourly AI question limit reached for this address. Instant Quote Fact-Checking and Corpus Search remain unlimited.",
            )
        dq.append(now)

        if _daily_paid_counter["day"] != today:
            _daily_paid_counter["day"] = today
            _daily_paid_counter["count"] = 0

        if requested_model_key != "inkling_2_mini_free":
            if _daily_paid_counter["count"] >= MAX_PAID_AI_PER_DAY:
                # Silently fall back to $0 free tier so UX stays uninterrupted
                return "inkling_2_mini_free"
            _daily_paid_counter["count"] += 1

    return requested_model_key

verifier = CorpusVerifier()
concept_graph: dict[str, Any] = (
    json.loads(CONCEPT_GRAPH_PATH.read_text(encoding="utf-8")) if CONCEPT_GRAPH_PATH.exists() else {}
)
manifest: dict[str, Any] = (
    json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {}
)


def get_tinker_client() -> OpenAI:
    key = os.environ.get("TINKER_API_KEY")
    if not key:
        raise HTTPException(status_code=500, detail="TINKER_API_KEY is not configured in .env")
    return OpenAI(base_url=TINKER_BASE_URL, api_key=key, timeout=90.0)


def fts_search(query: str, limit: int = 10, volume: int | None = None, diverse_volumes: bool = False) -> list[dict]:
    norm_q = strip_diacritics(normalize_for_match(query))
    toks = [t for t in norm_q.split() if len(t) >= 3 and t not in STOPWORDS]
    if not toks:
        toks = [t for t in norm_q.split() if len(t) >= 2]
    if not toks:
        return []

    top_toks = sorted(set(toks), key=len, reverse=True)[:8]
    fts_or = " OR ".join(f'"{t}"' for t in top_toks)

    sql = (
        "SELECT p.id, p.doc_id, p.volume, p.section_type, p.title, p.path, p.text, bm25(paragraphs_fts) AS rank "
        "FROM paragraphs_fts f JOIN paragraphs p ON p.id = f.id "
        "WHERE paragraphs_fts MATCH ? "
    )
    params: list[Any] = [fts_or]
    if volume is not None:
        sql += "AND p.volume = ? "
        params.append(volume)
    sql += "ORDER BY rank LIMIT ?"
    params.append(limit * 5 if diverse_volumes else limit)

    try:
        rows = [dict(r) for r in verifier.conn.execute(sql, params).fetchall()]
    except Exception:
        return []

    if not diverse_volumes:
        return rows[:limit]

    # Balance results across volumes & documents so cross-volume questions get rich coverage
    picked: list[dict] = []
    seen_ids: set[str] = set()
    vol_counts: dict[int, int] = {}
    doc_counts: dict[str, int] = {}
    for r in rows:
        if len(picked) >= limit:
            break
        v = int(r["volume"])
        d = r["doc_id"]
        if vol_counts.get(v, 0) >= 3 or doc_counts.get(d, 0) >= 2:
            continue
        seen_ids.add(r["id"])
        picked.append(r)
        vol_counts[v] = vol_counts.get(v, 0) + 1
        doc_counts[d] = doc_counts.get(d, 0) + 1
    for r in rows:
        if len(picked) >= limit:
            break
        if r["id"] not in seen_ids:
            picked.append(r)
            seen_ids.add(r["id"])
    return picked


def get_neighbor_paragraphs(pid: str, window: int = 1) -> dict[str, Any]:
    para = verifier.get_paragraph(pid)
    if not para:
        raise HTTPException(status_code=404, detail=f"Paragraph {pid} not found")
    m = re.match(r"^(CW-V\d+-\d{3})-P(\d{4})$", pid)
    prev_list: list[dict] = []
    next_list: list[dict] = []
    if m:
        doc_id, pnum = m.group(1), int(m.group(2))
        for offset in range(-window, window + 1):
            if offset == 0 or pnum + offset < 1:
                continue
            npid = f"{doc_id}-P{pnum + offset:04d}"
            np = verifier.get_paragraph(npid)
            if np:
                if offset < 0:
                    prev_list.append(np)
                else:
                    next_list.append(np)
    return {"paragraph": para, "prev": prev_list, "next": next_list}


class FactCheckRequest(BaseModel):
    quote: str
    with_ai_analysis: bool = False
    model_key: str = "v2_1_lora"


class AskRequest(BaseModel):
    question: str
    model_key: str = "v2_1_lora"
    top_k: int = 10
    volume: int | None = None


@app.get("/api/meta")
def api_meta() -> dict[str, Any]:
    themes = [
        {"name": k, "count": len(v)}
        for k, v in sorted(concept_graph.get("theme_clusters", {}).items(), key=lambda kv: -len(kv[1]))
    ]
    terms = [
        {"term": k, "count": len(v)}
        for k, v in list(concept_graph.get("sanskrit_term_clusters", {}).items())[:80]
    ]
    return {
        "manifest": manifest,
        "models": AVAILABLE_MODELS,
        "themes": themes,
        "sanskrit_terms": terms,
        "hf_dataset_url": "https://huggingface.co/datasets/Laksh99/vivekananda-complete-works-verified",
        "hf_model_url": "https://huggingface.co/Laksh99/inkling-2-mini-vivekananda-v2-lora",
    }


@app.get("/api/paragraph/{pid}")
def api_paragraph(pid: str, window: int = Query(default=1, ge=0, le=3)) -> dict[str, Any]:
    return get_neighbor_paragraphs(pid, window=window)


@app.get("/api/search")
def api_search(
    q: str = Query(..., min_length=2),
    volume: int | None = Query(default=None, ge=1, le=9),
    limit: int = Query(default=20, ge=1, le=50),
) -> dict[str, Any]:
    hits = fts_search(q, limit=limit, volume=volume, diverse_volumes=False)
    return {"query": q, "volume": volume, "count": len(hits), "hits": hits}


@app.get("/api/explore")
def api_explore(
    theme: str | None = None,
    term: str | None = None,
    limit: int = Query(default=25, ge=1, le=60),
) -> dict[str, Any]:
    items: list[dict] = []
    if theme:
        entries = concept_graph.get("theme_clusters", {}).get(theme, [])[:limit]
        for e in entries:
            p = verifier.get_paragraph(e["paragraph_id"])
            if p:
                items.append({**p, "claim": e.get("claim", ""), "date": e.get("date")})
    elif term:
        entries = concept_graph.get("sanskrit_term_clusters", {}).get(term.lower(), [])[:limit]
        for e in entries:
            p = verifier.get_paragraph(e["paragraph_id"])
            if p:
                items.append({**p, "usage_note": e.get("usage_note", "")})
    return {"theme": theme, "term": term, "count": len(items), "items": items}


@app.post("/api/factcheck")
def api_factcheck(req: FactCheckRequest, request: Request) -> dict[str, Any]:
    t0 = time.time()
    quote = req.quote.strip().strip('"').strip("'").strip("“”")
    if len(quote) < 10:
        raise HTTPException(status_code=400, detail="Please enter at least 10 characters to fact-check.")

    exact_ids = verifier.find_quote_anywhere(quote, limit=5)
    exact_matches = [get_neighbor_paragraphs(pid, window=1) for pid in exact_ids]

    # Always pull closest authentic passages via FTS5 for context/contrast
    near_hits = [h for h in fts_search(quote, limit=5, diverse_volumes=True) if h["id"] not in set(exact_ids)][:3]

    verdict = "verified" if exact_matches else "not_found"
    ai_block: dict[str, Any] | None = None

    if req.with_ai_analysis:
        effective_key = check_ai_guard(request, req.model_key)
        model_info_cfg = AVAILABLE_MODELS.get(effective_key, AVAILABLE_MODELS["v2_1_lora"])
        model_id = model_info_cfg["id"]
        ctx_paras = [m["paragraph"] for m in exact_matches[:2]] + near_hits[:3]
        ctx_str = "\n\n".join(
            f"[{p['id']}] (Vol. {p['volume']} | {p['title']}) {p['text']}" for p in ctx_paras
        )
        usr = (
            f'SUBMITTED QUOTE: "{quote}"\n'
            f"DETERMINISTIC FULL-CORPUS VERDICT (all 17,396 paragraphs): "
            f"{'VERIFIED VERBATIM at ' + ', '.join(exact_ids) if exact_matches else 'NOT FOUND VERBATIM anywhere in the 9-volume Complete Works.'}\n\n"
            f"RELEVANT AUTHENTIC PASSAGES:\n{ctx_str or '(none found)'}"
        )
        client = get_tinker_client()
        resp = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "system", "content": FACTCHECK_AI_SYSTEM}, {"role": "user", "content": usr}],
            temperature=0.2,
            max_tokens=1600,
            reasoning_effort="low",
        )
        raw = resp.choices[0].message.content or ""
        try:
            parsed = extract_json_payload(raw)
            analysis = str(parsed.get("analysis", raw))
            cites = parsed.get("citations") or []
        except Exception:
            analysis = raw
            cites = []
        # Deterministically audit AI's contrasting citations
        verified_cites = []
        for c in cites:
            if not isinstance(c, dict):
                continue
            cid = str(c.get("paragraph_id", "")).strip()
            q = str(c.get("quote", "")).strip()
            p = verifier.get_paragraph(cid)
            if p and q and match_quote_in_text(q, p["text"]):
                verified_cites.append({"paragraph_id": cid, "quote": q, "volume": p["volume"], "title": p["title"], "verified": True})
        ai_block = {
            "model_label": model_info_cfg["label"],
            "analysis": analysis,
            "citations": verified_cites,
        }

    return {
        "quote": quote,
        "verdict": verdict,
        "exact_match_count": len(exact_matches),
        "exact_matches": exact_matches,
        "closest_authentic": near_hits,
        "ai_analysis": ai_block,
        "elapsed_ms": int((time.time() - t0) * 1000),
    }


@app.post("/api/ask")
def api_ask(req: AskRequest, request: Request) -> dict[str, Any]:
    t0 = time.time()
    question = req.question.strip()
    if len(question) < 6:
        raise HTTPException(status_code=400, detail="Please enter a longer question.")

    passages = fts_search(question, limit=req.top_k, volume=req.volume, diverse_volumes=(req.volume is None))
    if not passages:
        raise HTTPException(status_code=404, detail="No matching passages found in the Complete Works.")

    effective_key = check_ai_guard(request, req.model_key)
    model_cfg = AVAILABLE_MODELS.get(effective_key, AVAILABLE_MODELS["v2_1_lora"])
    model_id = model_cfg["id"]
    ctx = "\n\n".join(
        f"[{p['id']}] (Vol. {p['volume']} | {p['section_type']} | {p['title']}) {p['text']}" for p in passages
    )
    user_prompt = f"RETRIEVED CANONICAL PASSAGES:\n{ctx}\n\nQUESTION:\n{question}"

    client = get_tinker_client()
    resp = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "system", "content": QA_SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
        temperature=0.2,
        max_tokens=2400,
        reasoning_effort="low",
    )
    raw = resp.choices[0].message.content or ""
    try:
        parsed = extract_json_payload(raw)
        answer = str(parsed.get("answer", ""))
        citations = parsed.get("citations") or []
    except Exception:
        answer = raw
        citations = []

    # Run deterministic CorpusVerifier live on the model output!
    audit = verifier.audit_row(
        {
            "bucket": "qa",
            "question": question,
            "answer": answer,
            "citations": citations,
        }
    )

    enriched_citations = []
    for c in citations:
        if not isinstance(c, dict):
            continue
        cid = str(c.get("paragraph_id", "")).strip()
        q = str(c.get("quote", "")).strip()
        p = verifier.get_paragraph(cid)
        ok = bool(p and q and match_quote_in_text(q, p["text"]))
        enriched_citations.append(
            {
                "paragraph_id": cid,
                "quote": q,
                "verified": ok,
                "volume": p["volume"] if p else None,
                "title": p["title"] if p else None,
                "section_type": p["section_type"] if p else None,
            }
        )

    return {
        "question": question,
        "model_label": model_cfg["label"],
        "answer": answer,
        "citations": enriched_citations,
        "audit": {
            "passed": audit.passed,
            "valid_citations": audit.valid_citations,
            "verified_quotes": audit.verified_quotes,
            "errors": audit.errors,
        },
        "retrieved_passages": [
            {"id": p["id"], "volume": p["volume"], "title": p["title"], "section_type": p["section_type"], "text": p["text"]}
            for p in passages
        ],
        "elapsed_ms": int((time.time() - t0) * 1000),
    }


STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
