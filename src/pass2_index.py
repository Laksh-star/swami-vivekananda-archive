"""Pass 2: Full-corpus structured metadata, thematic tagging, Sanskrit glossary index,
and cross-volume concept graph over all 9 volumes using Inkling-2-Small (594B).

Resumable per doc_id with a hard USD budget circuit breaker.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tqdm import tqdm

from tinker_client import BudgetExceededError, CostTracker, chat_json, make_openai_client
from verifier import CorpusVerifier

ROOT = Path(__file__).resolve().parents[1]
CANONICAL_DIR = ROOT / "data" / "canonical"
OUT_DIR = ROOT / "data" / "passes" / "pass2_index"

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Small"

SYSTEM_PROMPT = """You are an expert historian and Indologist indexing The Complete Works of Swami Vivekananda (9 volumes).
Given a document (lecture, treatise, epistle, poem, or conversation) with canonical paragraph IDs [CW-V#-###-P####],
extract precise structured metadata strictly from the text. Never invent dates, locations, or paragraph IDs.
Return ONLY valid JSON matching the requested schema."""

ALLOWED_THEMES = [
    "Advaita Vedanta & Non-Dualism",
    "Karma Yoga & Action",
    "Bhakti Yoga & Devotion",
    "Raja Yoga & Meditation",
    "Jnana Yoga & Knowledge",
    "Maya, Atman & Brahman",
    "Education & Character Building",
    "Social Reform, Caste & Women",
    "Science, Reason & Religion",
    "Universal Religion & Tolerance",
    "Indian History, Culture & Nationalism",
    "Renunciation, Sannyasa & Ethics",
    "Personal Letters, Organization & Mission",
    "Scriptural Commentary (Gita, Upanishads, Patanjali)",
    "World Religions (Buddhism, Christianity, Islam)",
]


def load_data() -> tuple[list[dict], dict[str, list[dict]]]:
    docs = [json.loads(l) for l in (CANONICAL_DIR / "documents.jsonl").open("r", encoding="utf-8")]
    paras_by_doc: dict[str, list[dict]] = {}
    with (CANONICAL_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            paras_by_doc.setdefault(p["doc_id"], []).append(p)
    return docs, paras_by_doc


def format_doc_excerpt(paras: list[dict], max_words: int = 2200) -> str:
    """Take opening, middle, and closing paragraphs if doc is very long so whole arc is represented."""
    total_w = sum(p["word_count"] for p in paras)
    if total_w <= max_words:
        chosen = paras
    else:
        chosen = []
        w = 0
        # Opening 50%
        for p in paras:
            if w + p["word_count"] > int(max_words * 0.55) and chosen:
                break
            chosen.append(p)
            w += p["word_count"]
        # Middle sample + closing
        rem = paras[len(chosen) :]
        if rem:
            mid_idx = len(rem) // 2
            for p in rem[mid_idx : mid_idx + 4] + rem[-4:]:
                if p not in chosen and w + p["word_count"] <= max_words:
                    chosen.append(p)
                    w += p["word_count"]
    return "\n\n".join(f"[{p['id']}] {p['text']}" for p in chosen)


def index_one_doc(
    client,
    tracker: CostTracker,
    model: str,
    doc: dict,
    paras: list[dict],
) -> dict[str, Any]:
    excerpt = format_doc_excerpt(paras)
    themes_str = ", ".join(f'"{t}"' for t in ALLOWED_THEMES)
    user_prompt = f"""Document ID: {doc['doc_id']}
Volume: {doc['volume']} | Path: {doc['path']} | Type: {doc['section_type']}
Hints: date={doc.get('date_hint')}, location={doc.get('location_hint')}, recipient={doc.get('recipient_hint')}

TEXT:
{excerpt}

Return a JSON object with:
{{
  "doc_id": "{doc['doc_id']}",
  "date": "YYYY or specific date string if explicitly stated in text, else null",
  "location": "City/place if explicitly stated, else null",
  "recipient_or_audience": "Recipient (for letters) or audience if stated, else null",
  "summary": "2-3 sentence scholarly summary of the core thesis/content.",
  "themes": ["1 to 3 themes chosen ONLY from: {themes_str}"],
  "sanskrit_terms": [
    {{"term": "e.g. Maya", "paragraph_id": "CW-...", "usage_note": "short note on how Vivekananda uses it here"}}
  ],
  "key_passages": [
    {{"paragraph_id": "CW-...", "theme": "one of the allowed themes", "claim": "1-sentence core claim in this paragraph"}}
  ]
}}
Limit sanskrit_terms to <= 5 and key_passages to 2-5 high-value anchor paragraphs."""

    payload, _ = chat_json(
        client=client,
        tracker=tracker,
        model=model,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        temperature=0.2,
        max_tokens=2400,
        reasoning_effort="low",
    )
    if not isinstance(payload, dict):
        raise ValueError(f"Expected dict for {doc['doc_id']}, got {type(payload)}")
    payload["doc_id"] = doc["doc_id"]
    payload["volume"] = doc["volume"]
    payload["section_type"] = doc["section_type"]
    payload["title"] = doc["title"]
    return payload


def build_concept_graph(index_records: list[dict], verifier: CorpusVerifier) -> dict[str, Any]:
    """Assemble cross-volume passage clusters grouped by theme and by Sanskrit term."""
    theme_clusters: dict[str, list[dict]] = {}
    term_clusters: dict[str, list[dict]] = {}

    for rec in index_records:
        vol = int(rec["volume"])
        for kp in rec.get("key_passages") or []:
            if not isinstance(kp, dict):
                continue
            pid = str(kp.get("paragraph_id", "")).strip()
            theme = str(kp.get("theme", "")).strip()
            if not pid or not verifier.get_paragraph(pid):
                continue
            if theme not in ALLOWED_THEMES:
                # fallback to first valid doc theme
                doc_themes = [t for t in (rec.get("themes") or []) if t in ALLOWED_THEMES]
                theme = doc_themes[0] if doc_themes else "Advaita Vedanta & Non-Dualism"
            theme_clusters.setdefault(theme, []).append(
                {
                    "paragraph_id": pid,
                    "doc_id": rec["doc_id"],
                    "volume": vol,
                    "section_type": rec.get("section_type", "lecture"),
                    "title": rec.get("title", ""),
                    "date": rec.get("date"),
                    "claim": kp.get("claim", ""),
                }
            )

        for st in rec.get("sanskrit_terms") or []:
            if not isinstance(st, dict):
                continue
            term = str(st.get("term", "")).strip().lower()
            pid = str(st.get("paragraph_id", "")).strip()
            if not term or not pid or not verifier.get_paragraph(pid):
                continue
            term_clusters.setdefault(term, []).append(
                {
                    "paragraph_id": pid,
                    "doc_id": rec["doc_id"],
                    "volume": vol,
                    "title": rec.get("title", ""),
                    "usage_note": st.get("usage_note", ""),
                }
            )

    # Filter term clusters to terms appearing across >= 2 documents
    multi_doc_terms = {
        k: v for k, v in term_clusters.items() if len({x["doc_id"] for x in v}) >= 2
    }
    return {
        "total_indexed_docs": len(index_records),
        "theme_counts": {k: len(v) for k, v in sorted(theme_clusters.items())},
        "theme_clusters": theme_clusters,
        "sanskrit_term_clusters": dict(
            sorted(multi_doc_terms.items(), key=lambda kv: len(kv[1]), reverse=True)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pass 2: Full-corpus indexing and concept graph.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--max-budget-usd", type=float, default=8.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--min-words", type=int, default=80)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    index_path = OUT_DIR / "chapter_index.jsonl"
    graph_path = OUT_DIR / "concept_graph.json"

    docs, paras_by_doc = load_data()
    eligible = [
        d for d in docs if d["word_count"] >= args.min_words and d["section_type"] != "editorial"
    ]

    done_ids: set[str] = set()
    existing_records: list[dict] = []
    if index_path.exists():
        for line in index_path.open("r", encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                done_ids.add(rec["doc_id"])
                existing_records.append(rec)

    todo = [d for d in eligible if d["doc_id"] not in done_ids]
    print(f"Pass 2: {len(eligible)} eligible docs, {len(done_ids)} already indexed, {len(todo)} remaining.")

    client = make_openai_client()
    tracker = CostTracker("pass2_index", max_budget_usd=args.max_budget_usd)
    errors = 0

    if todo:
        with index_path.open("a", encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                fut_map = {
                    pool.submit(index_one_doc, client, tracker, args.model, d, paras_by_doc[d["doc_id"]]): d
                    for d in todo
                    if d["doc_id"] in paras_by_doc
                }
                for fut in tqdm(as_completed(fut_map), total=len(fut_map), desc="Pass 2 Indexing"):
                    doc = fut_map[fut]
                    try:
                        rec = fut.result()
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        existing_records.append(rec)
                    except BudgetExceededError as be:
                        print(f"\nBUDGET CAP HIT: {be}")
                        pool.shutdown(wait=False, cancel_futures=True)
                        break
                    except Exception as exc:
                        errors += 1
                        if errors <= 10:
                            print(f"Error on {doc['doc_id']}: {exc}")

    verifier = CorpusVerifier()
    graph = build_concept_graph(existing_records, verifier)
    graph_path.write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "model": args.model,
        "indexed_docs": len(existing_records),
        "errors": errors,
        "themes": len(graph["theme_clusters"]),
        "multi_doc_sanskrit_terms": len(graph["sanskrit_term_clusters"]),
        "cost": tracker.summary(),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== PASS 2 SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
