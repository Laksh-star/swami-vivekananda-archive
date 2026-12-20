"""Swami Vivekananda Archive — Study App & Quote Fact-Checker Backend (FastAPI).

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
INDIC_LORA_MODEL = "tinker://fd1f43c2-93e4-5694-89ea-c643cd12b56b:train:0/sampler_weights/vivekananda_v3_indic_rl_final"
AVAILABLE_MODELS = {
    "v2_1_lora": {
        "id": DEFAULT_LORA_MODEL,
        "label": "Vivekananda v2.1 English LoRA (26B · Inkling-2-Mini SFT+RL)",
    },
    "v3_0_indic_lora": {
        "id": INDIC_LORA_MODEL,
        "label": "Vivekananda v3.0 Multilingual LoRA (26B · 8 Indian Languages)",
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

SUPPORTED_LANGUAGES: dict[str, dict[str, str]] = {
    "en": {"name": "English", "native": "English", "script": "Latin"},
    "hi": {"name": "Hindi", "native": "हिन्दी", "script": "Devanagari"},
    "bn": {"name": "Bengali", "native": "বাংলা", "script": "Bengali"},
    "ta": {"name": "Tamil", "native": "தமிழ்", "script": "Tamil"},
    "te": {"name": "Telugu", "native": "తెలుగు", "script": "Telugu"},
    "kn": {"name": "Kannada", "native": "ಕನ್ನಡ", "script": "Kannada"},
    "ml": {"name": "Malayalam", "native": "മലയാളം", "script": "Malayalam"},
    "mr": {"name": "Marathi", "native": "मराठी", "script": "Devanagari"},
    "gu": {"name": "Gujarati", "native": "ગુજરાતી", "script": "Gujarati"},
}

INDIC_SCRIPT_RANGES: list[tuple[int, int, str]] = [
    (0x0900, 0x097F, "hi"),  # Devanagari (Hindi / Marathi)
    (0x0980, 0x09FF, "bn"),  # Bengali
    (0x0A80, 0x0AFF, "gu"),  # Gujarati
    (0x0B80, 0x0BFF, "ta"),  # Tamil
    (0x0C00, 0x0C7F, "te"),  # Telugu
    (0x0C80, 0x0CFF, "kn"),  # Kannada
    (0x0D00, 0x0D7F, "ml"),  # Malayalam
]


def detect_script_language(text: str, ui_lang: str = "en") -> str:
    """Detect whether text is written in one of the supported Indian scripts."""
    counts: dict[str, int] = defaultdict(int)
    for ch in text:
        cp = ord(ch)
        for lo, hi, code in INDIC_SCRIPT_RANGES:
            if lo <= cp <= hi:
                counts[code] += 1
                break
    if not counts:
        return "en"
    best_code, best_cnt = max(counts.items(), key=lambda kv: kv[1])
    if best_cnt < 3:
        return "en"
    if best_code == "hi" and ui_lang == "mr":
        return "mr"
    return best_code


_bridge_cache: dict[tuple[str, str, str], dict[str, str]] = {}
_translation_cache: dict[tuple[str, str], str] = {}
_cache_lock = threading.Lock()

STOPWORDS = {
    "what", "does", "swami", "vivekananda", "about", "with", "that", "this", "from", "have",
    "which", "their", "there", "these", "those", "between", "through", "where", "when", "whom",
    "explain", "contrast", "compare", "according", "complete", "works", "quote", "following",
    "whether", "verify", "written", "wrote", "said", "actually", "meaning", "concept", "passage",
    "into", "your", "yourself", "only", "will", "would", "could", "should", "they", "them", "been",
}

QA_SYSTEM_PROMPT = """You are a rigorous scholar of The Complete Works of Swami Vivekananda (9 volumes, 1893-1902).
You are given retrieved canonical passages with IDs [CW-V#-###-P####]. Some or all passages may be distractors.
RULES:
1. Answer clearly and scholarly using ONLY genuinely relevant passages. Ignore distractors. Never use generic self-help clichés.
2. Cite paragraph IDs inline in brackets, e.g. [CW-V2-014-P0008].
3. Every quote in "citations" and any direct quotation (>=5 words) in "answer" MUST be copied CHARACTER-FOR-CHARACTER VERBATIM from the exact cited paragraph.
4. CRITICAL HONESTY RULE: Never force an answer by stretching accidental word homonyms (for example, do not cite "tips of my ears" for "shopping tips") or inventing links to post-1902 modern concepts (such as Bitcoin, e-commerce, smartphones, or coding). If the retrieved passages do NOT genuinely address the question, set "supported" to false, set "citations" to [], and state honestly in "answer" that The Complete Works of Swami Vivekananda (1893-1902) do not cover this topic.
Return ONLY valid JSON: {"supported": true, "answer": "...", "citations": [{"paragraph_id": "CW-...", "quote": "exact verbatim substring"}]}."""

ARCHIVE_DOMAIN_MARKERS = (
    "vivekananda", "swamiji", "ramakrishna", "paramahamsa", "paramahasma", "sarada",
    "vedanta", "advaita", "dvaita", "vishishtadvaita", "upanishad", "gita", "patanjali",
    "atman", "brahman", "maya", "karma", "bhakti", "jnana", "raja yoga", "sannyasa",
    "prana", "samadhi", "shakti", "dakshineswar", "belur", "nivedita", "alasinga",
    "विवेकान", "रामकृष्ण", "वेदान्त", "वेदांत", "বিবেকানন্দ", "রামকৃষ্ণ", "বেদান্ত",
    "விவேகானந்தர்", "ராமகிருஷ்ண", "வேதாந்த", "వివేకానంద", "రామకృష్ణ", "వేదాంత",
    "ವಿವೇಕಾನಂದ", "ರಾಮಕೃಷ್ಣ", "ವೇದಾಂತ", "വിവേകാനന്ദ", "രാമകൃഷ്ണ", "വേദാന്ത",
    "વિવેકાનંદ", "રામકૃષ્ણ", "વેદાન્ત",
)


def has_archive_domain_marker(text: str) -> bool:
    low = strip_diacritics(text).lower()
    return any(tok in low for tok in ARCHIVE_DOMAIN_MARKERS)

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


def bridge_to_english(text: str, src_lang: str, request: Request, kind: str = "quote") -> dict[str, str]:
    """Translate an Indian-language quote/question into English + FTS5 search keywords."""
    cache_key = (kind, src_lang, text.strip())
    with _cache_lock:
        if cache_key in _bridge_cache:
            return _bridge_cache[cache_key]

    lang_info = SUPPORTED_LANGUAGES.get(src_lang, SUPPORTED_LANGUAGES["hi"])
    effective_key = check_ai_guard(request, "inkling_2_small")
    model_id = AVAILABLE_MODELS.get(effective_key, AVAILABLE_MODELS["inkling_2_small"])["id"]
    client = get_tinker_client()
    sys_msg = (
        "You are a precise translator for The Complete Works of Swami Vivekananda (English canonical edition). "
        "Translate the user's input from "
        f"{lang_info['name']} ({lang_info['native']}) into faithful, exact English preserving negation, subject, and intent "
        "(for example, 'not to deify/idolize X' must stay 'not to deify/idolize X', never invert or split the clause). "
        "Use Vivekananda's canonical vocabulary where relevant (e.g., Arise, awake, stop not till the goal is reached; Strength is life, weakness is death; Maya, Atman, Brahman, Ramakrishna, Incarnation, Avatara, Karma Yoga). "
        'Return ONLY valid JSON: {"english": "faithful English translation", "keywords": "4 to 8 distinctive English search keywords"}.'
    )
    resp = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": text}],
        temperature=0.0,
        max_tokens=400,
        reasoning_effort="low",
    )
    raw = resp.choices[0].message.content or ""
    try:
        parsed = extract_json_payload(raw)
        result = {
            "english": str(parsed.get("english") or text).strip(),
            "keywords": str(parsed.get("keywords") or parsed.get("english") or text).strip(),
        }
    except Exception:
        cleaned = raw.strip() or text
        result = {"english": cleaned, "keywords": cleaned}

    with _cache_lock:
        if len(_bridge_cache) > 256:
            _bridge_cache.clear()
        _bridge_cache[cache_key] = result
    return result


def plan_qa_retrieval(question: str, src_lang: str, target_lang: str, request: Request) -> dict[str, Any]:
    """Unified scholarly query planner & allow-by-default scope gate for English & Indian-language Q&A.

    Fixes spelling typos (e.g. Paramahasma -> Ramakrishna Paramahamsa), preserves exact intent
    across Indian languages, detects section filters (e.g. 'letters' -> 'epistle'), expands
    modern wording into 19th-century Vivekananda vocabulary, and blocks unmistakably off-topic
    general/modern tasks (e.g., e-commerce shopping tips, cooking recipes, coding help).
    """
    cache_key = ("qa_plan_v2", f"{src_lang}:{target_lang}", question.strip())
    with _cache_lock:
        if cache_key in _bridge_cache:
            return _bridge_cache[cache_key]

    lang_info = SUPPORTED_LANGUAGES.get(src_lang, SUPPORTED_LANGUAGES["en"])
    target_info = SUPPORTED_LANGUAGES.get(target_lang, SUPPORTED_LANGUAGES["en"])
    effective_key = check_ai_guard(request, "inkling_2_small")
    model_id = AVAILABLE_MODELS.get(effective_key, AVAILABLE_MODELS["inkling_2_small"])["id"]
    client = get_tinker_client()
    sys_msg = (
        "You are a search-query planner and scope gate for The Complete Works of Swami Vivekananda (9 volumes, 1893-1902 English edition).\n"
        f"The user's question is in {lang_info['name']} ({lang_info['native']}). Output any refusal message in {target_info['name']} ({target_info['native']}).\n"
        "TASKS:\n"
        "1. `in_scope` (boolean, ALLOW-BY-DEFAULT): Set to `true` for ANY question about Swami Vivekananda, The Complete Works, Sri Ramakrishna, Vedanta, Yoga, Upanishads, Gita, spirituality, meditation, mind/fear/strength/character, ethics, education, Indian history/culture/society, caste/women, world religions, or science & religion—even if implicit and not naming Vivekananda. "
        "Set to `false` ONLY if the question is unmistakably an unrelated modern/practical task (e.g., e-commerce shopping tips, cooking recipes, programming/debugging, stock picks, sports scores, travel bookings, medical/tax advice). WHEN IN DOUBT, ALWAYS SET `in_scope` TO `true`.\n"
        "2. `strict_grounding_check` (boolean): Set to `true` if `in_scope` is `true` BUT the question asks about a post-1902 modern invention/concept (e.g., Bitcoin, e-commerce, smartphones, AI, internet, social media) that is unlikely to exist literally in 1893-1902 texts; otherwise `false`.\n"
        "3. `refusal_message`: If `in_scope` is `false`, write a polite, concise 2-sentence explanation in "
        f"{target_info['name']} ({target_info['native']}) explaining that Swami Vivekananda Archive answers questions grounded exclusively in The Complete Works of Swami Vivekananda (Volumes 1-9, 1893-1902) and inviting the user to ask about his teachings, letters, lectures, or Vedanta philosophy. Otherwise empty string \"\".\n"
        "4. `english`: Faithfully translate (or clean typos if already English) the question into clear English, strictly preserving negation and intent "
        "(e.g., Telugu 'రామకృష్ణ పరమహంసను దేవుడిని చేసి విగ్రహారాధన వద్దు అని ఉత్తరాలలో చెప్పారా' = 'Did Swami Vivekananda say in his letters that we should not deify/idolize Ramakrishna Paramahamsa?').\n"
        "5. `anchor_terms`: 1 to 2 core single-word proper nouns or primary topic anchors that MUST appear in the retrieved passages (e.g., ['ramakrishna'], ['maya'], ['education'], ['karma']). Omit generic words like 'swami', 'vivekananda', 'letters', 'say'.\n"
        "6. `concept_terms`: 5 to 9 single-word 19th-century Vivekananda vocabulary terms & synonyms matching the question's actual theme.\n"
        "7. `section_type`: If the user explicitly asks about his letters/epistles, output 'epistle'; lectures -> 'lecture'; poems -> 'poem'; conversations -> 'conversation'; otherwise null.\n"
        'Return ONLY valid JSON: {"in_scope": true, "strict_grounding_check": false, "refusal_message": "", "english": "...", "anchor_terms": ["..."], "concept_terms": ["..."], "section_type": "epistle" | null}.'
    )
    resp = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": question}],
        temperature=0.0,
        max_tokens=500,
        reasoning_effort="low",
    )
    raw = resp.choices[0].message.content or ""
    try:
        parsed = extract_json_payload(raw)
        in_scope = parsed.get("in_scope") is not False
        strict_check = bool(parsed.get("strict_grounding_check", False))
        # Hard keyword bypass: never block questions that explicitly mention Vivekananda / Vedanta domain terms
        if not in_scope and has_archive_domain_marker(question):
            in_scope = True
            strict_check = True
        sec = parsed.get("section_type")
        if sec not in ("epistle", "lecture", "conversation", "poem", "treatise"):
            sec = None
        anchors = [
            strip_diacritics(normalize_for_match(str(t))).split()[0]
            for t in (parsed.get("anchor_terms") or [])
            if str(t).strip()
        ]
        concepts = [
            strip_diacritics(normalize_for_match(str(t))).split()[0]
            for t in (parsed.get("concept_terms") or [])
            if str(t).strip()
        ]
        result = {
            "in_scope": in_scope,
            "strict_grounding_check": strict_check,
            "refusal_message": str(parsed.get("refusal_message") or "").strip(),
            "english": str(parsed.get("english") or question).strip(),
            "anchor_terms": [t for t in anchors if len(t) >= 3 and t not in STOPWORDS][:2],
            "concept_terms": [t for t in concepts if len(t) >= 3 and t not in STOPWORDS][:10],
            "section_type": sec,
        }
    except Exception:
        result = {
            "in_scope": True,
            "strict_grounding_check": False,
            "refusal_message": "",
            "english": question,
            "anchor_terms": [],
            "concept_terms": [],
            "section_type": None,
        }

    with _cache_lock:
        if len(_bridge_cache) > 256:
            _bridge_cache.clear()
        _bridge_cache[cache_key] = result
    return result


def audit_multilingual_answer(answer: str, citations: list[Any]) -> dict[str, Any]:
    """Deterministic citation & verbatim English quote audit for non-English answers."""
    errors: list[str] = []
    valid_citations = 0
    verified_quotes = 0
    cited_ids_in_answer = set(CITE_ID_RE.findall(answer))

    if len(answer.strip()) < 30:
        errors.append("Answer too short.")
    for cid in cited_ids_in_answer:
        if not verifier.get_paragraph(cid):
            errors.append(f"Non-existent paragraph ID in answer: {cid}")

    for c in citations:
        if not isinstance(c, dict):
            continue
        cid = str(c.get("paragraph_id", "")).strip()
        q = str(c.get("quote", "")).strip()
        p = verifier.get_paragraph(cid)
        if not p:
            errors.append(f"Non-existent paragraph_id: {cid}")
            continue
        valid_citations += 1
        if q:
            if match_quote_in_text(q, p["text"]):
                verified_quotes += 1
            else:
                errors.append(f"Quote mismatch for {cid}: '{q[:80]}'")

    if valid_citations == 0:
        errors.append("Answer has zero valid corpus citations.")
    if verified_quotes == 0:
        errors.append("Answer has zero verbatim-verified English source quotes.")

    return {
        "passed": len(errors) == 0,
        "valid_citations": valid_citations,
        "verified_quotes": verified_quotes,
        "errors": errors,
    }


def _run_fts_raw(
    fts_expr: str,
    limit: int,
    volume: int | None = None,
    section_type: str | None = None,
) -> list[dict]:
    sql = (
        "SELECT p.id, p.doc_id, p.volume, p.section_type, p.title, p.path, p.text, bm25(paragraphs_fts) AS rank "
        "FROM paragraphs_fts f JOIN paragraphs p ON p.id = f.id "
        "WHERE paragraphs_fts MATCH ? "
    )
    params: list[Any] = [fts_expr]
    if volume is not None:
        sql += "AND p.volume = ? "
        params.append(volume)
    if section_type is not None:
        sql += "AND p.section_type = ? "
        params.append(section_type)
    sql += "ORDER BY rank LIMIT ?"
    params.append(limit)
    try:
        return [dict(r) for r in verifier.conn.execute(sql, params).fetchall()]
    except Exception:
        return []


def _diversify_rows(rows: list[dict], limit: int) -> list[dict]:
    picked: list[dict] = []
    seen_ids: set[str] = set()
    vol_counts: dict[int, int] = {}
    doc_counts: dict[str, int] = {}
    for r in rows:
        if len(picked) >= limit:
            break
        if r["id"] in seen_ids:
            continue
        v = int(r["volume"])
        d = r["doc_id"]
        if vol_counts.get(v, 0) >= 4 or doc_counts.get(d, 0) >= 2:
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


def fts_search(
    query: str,
    limit: int = 10,
    volume: int | None = None,
    diverse_volumes: bool = False,
    section_type: str | None = None,
) -> list[dict]:
    norm_q = strip_diacritics(normalize_for_match(query))
    toks = [t for t in norm_q.split() if len(t) >= 3 and t not in STOPWORDS]
    if not toks:
        toks = [t for t in norm_q.split() if len(t) >= 2]
    if not toks:
        return []

    top_toks = sorted(set(toks), key=len, reverse=True)[:8]
    fts_or = " OR ".join(f'"{t}"' for t in top_toks)
    rows = _run_fts_raw(fts_or, limit * 5 if diverse_volumes else limit, volume=volume, section_type=section_type)
    if not diverse_volumes:
        return rows[:limit]
    return _diversify_rows(rows, limit)


def planned_fts_search(
    plan: dict[str, Any],
    fallback_query: str,
    limit: int = 10,
    volume: int | None = None,
) -> list[dict]:
    """Precision-first FTS5 retrieval combining anchor AND concept intersection + section filter."""
    anchors = plan.get("anchor_terms") or []
    concepts = plan.get("concept_terms") or []
    sec = plan.get("section_type")
    pool: list[dict] = []
    seen: set[str] = set()

    def _add(batch: list[dict]) -> None:
        for r in batch:
            if r["id"] not in seen:
                seen.add(r["id"])
                pool.append(r)

    # Tier 1: Anchor AND (Concepts) within requested section_type (e.g., epistles!)
    if anchors and concepts:
        anchor_expr = " AND ".join(f'"{a}"' for a in anchors)
        concept_expr = " OR ".join(f'"{c}"' for c in concepts)
        strict_expr = f"({anchor_expr}) AND ({concept_expr})"
        if sec:
            _add(_run_fts_raw(strict_expr, limit * 3, volume=volume, section_type=sec))
        _add(_run_fts_raw(strict_expr, limit * 3, volume=volume, section_type=None))

    # Tier 2: Single primary anchor AND (Concepts) if multi-anchor was too narrow
    if len(pool) < limit and len(anchors) >= 2 and concepts:
        concept_expr = " OR ".join(f'"{c}"' for c in concepts)
        for a in anchors:
            expr = f'"{a}" AND ({concept_expr})'
            if sec:
                _add(_run_fts_raw(expr, limit * 2, volume=volume, section_type=sec))
            _add(_run_fts_raw(expr, limit * 2, volume=volume, section_type=None))

    # Tier 3: Broad OR fallback using planned English + concepts
    if len(pool) < limit:
        broad_q = " ".join([plan.get("english") or fallback_query] + anchors + concepts)
        if sec:
            _add(fts_search(broad_q, limit=limit * 2, volume=volume, diverse_volumes=False, section_type=sec))
        _add(fts_search(broad_q, limit=limit * 3, volume=volume, diverse_volumes=False, section_type=None))

    return _diversify_rows(pool, limit)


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
    lang: str = "en"


class AskRequest(BaseModel):
    question: str
    model_key: str = "v2_1_lora"
    top_k: int = 10
    volume: int | None = None
    lang: str = "en"


class TranslatePassageRequest(BaseModel):
    paragraph_id: str
    lang: str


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
        "languages": SUPPORTED_LANGUAGES,
        "themes": themes,
        "sanskrit_terms": terms,
        "hf_dataset_url": "https://huggingface.co/datasets/Laksh99/vivekananda-complete-works-verified",
        "hf_model_url": "https://huggingface.co/Laksh99/inkling-2-mini-vivekananda-v2-lora",
        "hf_indic_model_url": "https://huggingface.co/Laksh99/inkling-2-mini-vivekananda-v3-indic-lora",
    }


@app.get("/api/paragraph/{pid}")
def api_paragraph(pid: str, window: int = Query(default=1, ge=0, le=3)) -> dict[str, Any]:
    return get_neighbor_paragraphs(pid, window=window)


@app.post("/api/translate-passage")
def api_translate_passage(req: TranslatePassageRequest, request: Request) -> dict[str, Any]:
    lang = req.lang if req.lang in SUPPORTED_LANGUAGES else "en"
    if lang == "en":
        raise HTTPException(status_code=400, detail="Select a non-English target language to translate.")
    para = verifier.get_paragraph(req.paragraph_id.strip())
    if not para:
        raise HTTPException(status_code=404, detail=f"Paragraph {req.paragraph_id} not found.")

    cache_key = (para["id"], lang)
    lang_info = SUPPORTED_LANGUAGES[lang]
    with _cache_lock:
        if cache_key in _translation_cache:
            return {
                "paragraph_id": para["id"],
                "lang": lang,
                "lang_name": lang_info["name"],
                "native_name": lang_info["native"],
                "translation": _translation_cache[cache_key],
                "cached": True,
            }

    effective_key = check_ai_guard(request, "inkling_2_small")
    model_id = AVAILABLE_MODELS.get(effective_key, AVAILABLE_MODELS["inkling_2_small"])["id"]
    client = get_tinker_client()
    sys_msg = (
        f"You are a dignified literary translator translating a canonical paragraph from The Complete Works of Swami Vivekananda "
        f"into faithful, natural {lang_info['name']} ({lang_info['native']}). "
        "Preserve Swami Vivekananda's philosophical tone and traditional Vedanta/Sanskrit terms (Atman, Brahman, Maya, Karma Yoga, etc.) accurately. "
        "Output ONLY the translated paragraph text with no preamble, notes, or markdown."
    )
    resp = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": para["text"]}],
        temperature=0.1,
        max_tokens=1400,
        reasoning_effort="low",
    )
    translated = (resp.choices[0].message.content or "").strip()
    if not translated:
        raise HTTPException(status_code=502, detail="Translation model returned an empty response.")

    with _cache_lock:
        if len(_translation_cache) > 256:
            _translation_cache.clear()
        _translation_cache[cache_key] = translated

    return {
        "paragraph_id": para["id"],
        "lang": lang,
        "lang_name": lang_info["name"],
        "native_name": lang_info["native"],
        "translation": translated,
        "cached": False,
    }


@app.get("/api/search")
def api_search(
    request: Request,
    q: str = Query(..., min_length=2),
    volume: int | None = Query(default=None, ge=1, le=9),
    limit: int = Query(default=20, ge=1, le=50),
    lang: str = Query(default="en"),
) -> dict[str, Any]:
    detected = detect_script_language(q, lang)
    search_q = q
    translated_query: str | None = None
    if detected != "en":
        bridged = bridge_to_english(q, detected, request, kind="search")
        search_q = bridged["keywords"] or bridged["english"]
        translated_query = search_q
    hits = fts_search(search_q, limit=limit, volume=volume, diverse_volumes=False)
    return {
        "query": q,
        "translated_query": translated_query,
        "volume": volume,
        "count": len(hits),
        "hits": hits,
    }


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
    if len(quote) < 6:
        raise HTTPException(status_code=400, detail="Please enter a longer quote to fact-check.")

    ui_lang = req.lang if req.lang in SUPPORTED_LANGUAGES else "en"
    detected_lang = detect_script_language(quote, ui_lang)
    response_lang = ui_lang if ui_lang != "en" else detected_lang
    translated_english: str | None = None

    if detected_lang == "en":
        if len(quote) < 10:
            raise HTTPException(status_code=400, detail="Please enter at least 10 characters to fact-check.")
        exact_ids = verifier.find_quote_anywhere(quote, limit=5)
        exact_matches = [get_neighbor_paragraphs(pid, window=1) for pid in exact_ids]
        near_hits = [h for h in fts_search(quote, limit=5, diverse_volumes=True) if h["id"] not in set(exact_ids)][:3]
        verdict = "verified" if exact_matches else "not_found"
    else:
        # Cross-lingual verification: bridge Indian-language quote to canonical English corpus
        bridged = bridge_to_english(quote, detected_lang, request, kind="quote")
        translated_english = bridged["english"]
        exact_ids = verifier.find_quote_anywhere(translated_english, limit=5)
        exact_matches = [get_neighbor_paragraphs(pid, window=1) for pid in exact_ids]
        near_hits = [
            h
            for h in fts_search(
                f"{translated_english} {bridged['keywords']}",
                limit=6,
                diverse_volumes=True,
            )
            if h["id"] not in set(exact_ids)
        ][:4]
        verdict = "translated_verified" if exact_matches else "not_found"

    ai_block: dict[str, Any] | None = None
    run_ai = req.with_ai_analysis or (detected_lang != "en")

    if run_ai:
        preferred_model = "inkling_2_small" if (detected_lang != "en" or response_lang != "en") else req.model_key
        effective_key = check_ai_guard(request, preferred_model)
        model_info_cfg = AVAILABLE_MODELS.get(effective_key, AVAILABLE_MODELS["v2_1_lora"])
        model_id = model_info_cfg["id"]
        ctx_paras = [m["paragraph"] for m in exact_matches[:2]] + near_hits[:3]
        ctx_str = "\n\n".join(
            f"[{p['id']}] (Vol. {p['volume']} | {p['title']}) {p['text']}" for p in ctx_paras
        )
        lang_info = SUPPORTED_LANGUAGES.get(response_lang, SUPPORTED_LANGUAGES["en"])
        lang_directive = (
            f"Write the 'analysis' field clearly and naturally in {lang_info['name']} ({lang_info['native']}). "
            "Keep every 'quote' inside 'citations' as an EXACT character-for-character verbatim ENGLISH substring from the provided canonical passages."
            if response_lang != "en"
            else ""
        )

        if detected_lang != "en":
            sys_prompt = (
                "You are a textual scholar fact-checking an Indian-language quote attributed to Swami Vivekananda "
                "against the canonical 9-volume English Complete Works.\n"
                "Judge STRICTLY whether the submitted quote is a genuine translation/direct rendition of one of the provided canonical passages:\n"
                '- Set "authentic_translation": true ONLY if the provided passages contain the exact corresponding Vivekananda saying/sentence (even with slight translation wording differences).\n'
                '- Set "authentic_translation": false for modern internet/WhatsApp misattributions, generic self-help slogans, or loose unrelated themes.\n'
                f"{lang_directive}\n"
                'Return ONLY valid JSON: {"authentic_translation": true/false, "analysis": "2-4 sentence scholarly verdict & comparison", "citations": [{"paragraph_id": "CW-...", "quote": "exact verbatim ENGLISH substring from provided passages"}]}.'
            )
            usr = (
                f'SUBMITTED QUOTE ({SUPPORTED_LANGUAGES[detected_lang]["name"]}): "{quote}"\n'
                f'ENGLISH TRANSLATION BRIDGE: "{translated_english}"\n'
                f"DIRECT ENGLISH SUBSTRING MATCH: {'YES at ' + ', '.join(exact_ids) if exact_matches else 'NO direct exact substring match'}\n\n"
                f"CLOSEST CANONICAL ENGLISH PASSAGES:\n{ctx_str or '(none found)'}"
            )
        else:
            sys_prompt = f"{FACTCHECK_AI_SYSTEM}\n{lang_directive}".strip()
            usr = (
                f'SUBMITTED QUOTE: "{quote}"\n'
                f"DETERMINISTIC FULL-CORPUS VERDICT (all 17,396 paragraphs): "
                f"{'VERIFIED VERBATIM at ' + ', '.join(exact_ids) if exact_matches else 'NOT FOUND VERBATIM anywhere in the 9-volume Complete Works.'}\n\n"
                f"RELEVANT AUTHENTIC PASSAGES:\n{ctx_str or '(none found)'}"
            )

        client = get_tinker_client()
        resp = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": usr}],
            temperature=0.15,
            max_tokens=1600,
            reasoning_effort="low",
        )
        raw = resp.choices[0].message.content or ""
        try:
            parsed = extract_json_payload(raw)
            analysis = str(parsed.get("analysis", raw))
            cites = parsed.get("citations") or []
            if detected_lang != "en" and not exact_matches and parsed.get("authentic_translation") is True:
                # Only upgrade to translated_verified if at least one cited English passage is verified
                has_valid_cite = any(
                    isinstance(c, dict)
                    and verifier.get_paragraph(str(c.get("paragraph_id", "")).strip())
                    and match_quote_in_text(
                        str(c.get("quote", "")).strip(),
                        verifier.get_paragraph(str(c.get("paragraph_id", "")).strip())["text"],
                    )
                    for c in cites
                )
                if has_valid_cite:
                    verdict = "translated_verified"
        except Exception:
            analysis = raw
            cites = []

        # Deterministically audit AI's canonical English citations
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
            "response_lang": response_lang,
        }

    return {
        "quote": quote,
        "verdict": verdict,
        "detected_lang": detected_lang,
        "translated_english": translated_english,
        "exact_match_count": len(exact_matches),
        "exact_matches": exact_matches,
        "closest_authentic": near_hits,
        "ai_analysis": ai_block,
        "elapsed_ms": int((time.time() - t0) * 1000),
    }


NOT_IN_CORPUS_MSG: dict[str, str] = {
    "en": "No passages matching this topic were found in The Complete Works of Swami Vivekananda (Volumes 1–9, 1893–1902). Please try asking about his lectures, letters, Vedanta, Yoga, education, or philosophy.",
    "hi": "स्वामी विवेकानन्द की सम्पूर्ण ग्रन्थावली (खण्ड 1–9, 1893–1902) में इस विषय से सम्बन्धित कोई प्रामाणिक अंश नहीं मिला। कृपया उनके व्याख्यानों, पत्रों, वेदान्त, योग या दर्शन से जुड़ा प्रश्न पूछें।",
    "bn": "স্বামী বিবেকানন্দের সম্পূর্ণ রচনাবলীতে (খণ্ড ১–৯, ১৮৯৩–১৯০২) এই বিষয়ের কোনো প্রামাণিক অংশ পাওয়া যায়নি। অনুগ্রহ করে তাঁর বক্তৃতা, পত্রাবলী, বেদান্ত, যোগ বা দর্শন নিয়ে প্রশ্ন করুন।",
    "ta": "சுவாமி விவேகானந்தரின் முழுமையான படைப்புகளில் (தொகுதிகள் 1–9, 1893–1902) இந்தத் தலைப்பு தொடர்பான பகுதிகள் எதுவும் காணப்படவில்லை. தயவுசெய்து அவரது உரைகள், கடிதங்கள், வேதாந்தம், யோகம் அல்லது தத்துவம் குறித்துக் கேளுங்கள்.",
    "te": "స్వామి వివేకానంద సంపూర్ణ రచనల్లో (సంపుటాలు 1–9, 1893–1902) ఈ అంశానికి సంబంధించిన భాగాలు ఏవీ లభించలేదు. దయచేసి ఆయన ప్రసంగాలు, ఉత్తరాలు, వేదాంతం, యోగం లేదా తత్వశాస్త్రంపై ప్రశ్నించండి.",
    "kn": "ಸ್ವಾಮಿ ವಿವೇಕಾನಂದರ ಸಂಪೂರ್ಣ ಕೃತಿಗಳಲ್ಲಿ (ಸಂಪುಟಗಳು 1–9, 1893–1902) ಈ ವಿಷಯಕ್ಕೆ ಸಂಬಂಧಿಸಿದ ಯಾವುದೇ ಭಾಗಗಳು ಕಂಡುಬಂದಿಲ್ಲ. ದಯವಿಟ್ಟು ಅವರ ಭಾಷಣಗಳು, ಪತ್ರಗಳು, ವೇದಾಂತ, ಯೋಗ ಅಥವಾ ತತ್ವಶಾಸ್ತ್ರದ ಕುರಿತು ಕೇಳಿ.",
    "ml": "സ്വാമി വിവേകാനന്ദന്റെ സമ്പൂർണ്ണ കൃതികളിൽ (വാല്യങ്ങൾ 1–9, 1893–1902) ഈ വിഷയവുമായി ബന്ധപ്പെട്ട ഭാഗങ്ങളൊന്നും കണ്ടെത്തിയില്ല. ദയവായി അദ്ദേഹത്തിന്റെ പ്രസംഗങ്ങൾ, കത്തുകൾ, വേദാന്തം, യോഗം അല്ലെങ്കിൽ ദർശനത്തെക്കുറിച്ച് ചോദിക്കുക.",
    "mr": "स्वामी विवेकानंदांच्या संपूर्ण ग्रंथावलीत (खंड १–९, १८९३–१९०२) या विषयाशी संबंधित कोणताही उतारा आढळला नाही. कृपया त्यांची व्याख्याने, पत्रे, वेदांत, योग किंवा तत्त्वज्ञानाबद्दल प्रश्न विचारा.",
    "gu": "સ્વામી વિવેકાનંદની સંપૂર્ણ ગ્રંથાવલિમાં (ખંડ ૧–૯, ૧૮૯૩–૧૯૦૨) આ વિષયને લગતો કોઈ અંશ મળ્યો નથી. કૃપા કરીને તેમના વ્યાખ્યાનો, પત્રો, વેદાન્ત, યોગ અથવા દર્શન વિશે પ્રશ્ન પૂછો.",
}


@app.post("/api/ask")
def api_ask(req: AskRequest, request: Request) -> dict[str, Any]:
    t0 = time.time()
    question = req.question.strip()
    if len(question) < 6:
        raise HTTPException(status_code=400, detail="Please enter a longer question.")

    ui_lang = req.lang if req.lang in SUPPORTED_LANGUAGES else "en"
    detected_lang = detect_script_language(question, ui_lang)
    target_lang = ui_lang if ui_lang != "en" else detected_lang
    translated_question: str | None = None

    # Unified scholarly retrieval planner & allow-by-default scope gate
    plan = plan_qa_retrieval(question, detected_lang, target_lang, request)
    if detected_lang != "en":
        translated_question = plan["english"]

    # Layer 1: Short-circuit unmistakably out-of-scope modern/general requests before retrieval
    if not plan.get("in_scope", True):
        refusal = plan.get("refusal_message") or (
            "Swami Vivekananda Archive answers questions grounded exclusively in The Complete Works of Swami Vivekananda "
            "(Volumes 1–9, 1893–1902). This question appears outside the scope of the archive—please try asking about "
            "his lectures, letters, Vedanta, Yoga, education, or philosophy."
        )
        return {
            "question": question,
            "translated_question": translated_question,
            "target_lang": target_lang,
            "status": "out_of_scope",
            "model_label": AVAILABLE_MODELS["inkling_2_small"]["label"],
            "answer": refusal,
            "citations": [],
            "audit": {
                "passed": True,
                "status": "out_of_scope",
                "valid_citations": 0,
                "verified_quotes": 0,
                "errors": [],
            },
            "retrieved_passages": [],
            "elapsed_ms": int((time.time() - t0) * 1000),
        }

    passages = planned_fts_search(plan, fallback_query=question, limit=req.top_k, volume=req.volume)
    if not passages:
        return {
            "question": question,
            "translated_question": translated_question,
            "target_lang": target_lang,
            "status": "not_in_corpus",
            "model_label": AVAILABLE_MODELS["inkling_2_small"]["label"],
            "answer": NOT_IN_CORPUS_MSG.get(target_lang, NOT_IN_CORPUS_MSG["en"]),
            "citations": [],
            "audit": {
                "passed": True,
                "status": "not_in_corpus",
                "valid_citations": 0,
                "verified_quotes": 0,
                "errors": [],
            },
            "retrieved_passages": [],
            "elapsed_ms": int((time.time() - t0) * 1000),
        }

    # Prefer Inkling-2-Small (594B) for Indic scripts (if user kept English LoRA) OR when strict anachronism grounding is needed
    requested_model = req.model_key
    if target_lang != "en" and requested_model == "v2_1_lora":
        requested_model = "inkling_2_small"
    if plan.get("strict_grounding_check") and requested_model in ("v2_1_lora", "v3_0_indic_lora"):
        requested_model = "inkling_2_small"

    ctx = "\n\n".join(
        f"[{p['id']}] (Vol. {p['volume']} | {p['section_type']} | {p['title']}) {p['text']}" for p in passages
    )
    user_prompt = f"RETRIEVED CANONICAL PASSAGES:\n{ctx}\n\nQUESTION:\n{question}"

    sys_prompt = QA_SYSTEM_PROMPT
    if target_lang != "en":
        lang_info = SUPPORTED_LANGUAGES[target_lang]
        sys_prompt = (
            f"{QA_SYSTEM_PROMPT}\n"
            f"LANGUAGE RULE:\n"
            f"- Write the 'answer' field naturally, fluently, and scholarly in {lang_info['name']} ({lang_info['native']}).\n"
            f"- Keep inline citation IDs exact as [CW-V#-###-P####].\n"
            f"- Do NOT place translated paraphrases inside straight double quotes \"\" in the {lang_info['name']} prose.\n"
            f"- Every 'quote' in the 'citations' array MUST remain an EXACT CHARACTER-FOR-CHARACTER VERBATIM ENGLISH SUBSTRING from the cited canonical passage so our deterministic verifier can audit it."
        )

    def _run_model(mkey: str) -> tuple[dict[str, str], bool, str, list[Any], dict[str, Any]]:
        eff_key = check_ai_guard(request, mkey)
        mcfg = AVAILABLE_MODELS.get(eff_key, AVAILABLE_MODELS["v2_1_lora"])
        client = get_tinker_client()
        resp = client.chat.completions.create(
            model=mcfg["id"],
            messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
            temperature=0.15,
            max_tokens=2400,
            reasoning_effort="low",
        )
        raw = resp.choices[0].message.content or ""
        supported = True
        try:
            parsed = extract_json_payload(raw)
            supported = parsed.get("supported") is not False
            ans = str(parsed.get("answer", ""))
            cites = parsed.get("citations") or []
        except Exception:
            ans = raw
            cites = []
        if not supported:
            return mcfg, False, ans, [], {
                "passed": True,
                "status": "not_in_corpus",
                "valid_citations": 0,
                "verified_quotes": 0,
                "errors": [],
            }
        if target_lang == "en":
            a_obj = verifier.audit_row({"bucket": "qa", "question": question, "answer": ans, "citations": cites})
            a_dict = {
                "passed": a_obj.passed,
                "status": "verified" if a_obj.passed else "warning",
                "valid_citations": a_obj.valid_citations,
                "verified_quotes": a_obj.verified_quotes,
                "errors": a_obj.errors,
            }
        else:
            a_dict = audit_multilingual_answer(ans, cites)
            a_dict["status"] = "verified" if a_dict["passed"] else "warning"
        return mcfg, True, ans, cites, a_dict

    model_cfg, is_supported, answer, citations, audit_dict = _run_model(requested_model)

    # Anti-hallucination & anti-lazy-refusal safety check:
    # If a 26B LoRA either failed verbatim verification OR claimed `supported=False`,
    # double-check once with 594B Inkling-2-Small so we neither hallucinate nor falsely refuse a genuine question.
    if requested_model in ("v2_1_lora", "v3_0_indic_lora") and ((not is_supported) or (not audit_dict["passed"])):
        fb_cfg, fb_sup, fb_ans, fb_cites, fb_audit = _run_model("inkling_2_small")
        if fb_sup and (fb_audit["passed"] or fb_audit["verified_quotes"] > audit_dict["verified_quotes"]):
            model_cfg, is_supported, answer, citations, audit_dict = fb_cfg, fb_sup, fb_ans, fb_cites, fb_audit
        elif not fb_sup:
            model_cfg, is_supported, answer, citations, audit_dict = fb_cfg, False, fb_ans, [], fb_audit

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

    status = "not_in_corpus" if not is_supported else ("verified" if audit_dict["passed"] else "warning")
    return {
        "question": question,
        "translated_question": translated_question,
        "target_lang": target_lang,
        "status": status,
        "model_label": model_cfg["label"],
        "answer": answer,
        "citations": enriched_citations,
        "audit": audit_dict,
        "retrieved_passages": [
            {"id": p["id"], "volume": p["volume"], "title": p["title"], "section_type": p["section_type"], "text": p["text"]}
            for p in passages
        ],
        "elapsed_ms": int((time.time() - t0) * 1000),
    }


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
