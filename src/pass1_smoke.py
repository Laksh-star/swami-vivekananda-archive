"""Pass 1: $0 free-tier smoke test on thinkingmachines/Inkling-2-Mini:peft:65536:free.

1. Lists available Tinker models via the Tinker SDK so exact model IDs are confirmed.
2. Selects 10 diverse chapters/epistles across Volumes 1-9.
3. Generates ~30-50 sample rows across all 4 task buckets and runs CorpusVerifier.
4. Prints verifier pass rate and saves sample outputs for inspection.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

from dotenv import load_dotenv

from tinker_client import CostTracker, chat_json, make_openai_client
from verifier import CorpusVerifier

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

CANONICAL_DIR = ROOT / "data" / "canonical"
OUT_DIR = ROOT / "data" / "passes" / "pass1_smoke"

FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

SYSTEM_PROMPT = """You are a rigorous textual scholar of Swami Vivekananda's Complete Works (Advaita Ashrama / Wikisource 9-volume edition).
Your job is to create high-precision, citation-verified training examples grounded strictly in the provided canonical paragraphs.

STRICT RULES:
1. Maintain a crisp, neutral, scholarly tone. Never use generic motivational or self-help clichés.
2. Every quote inside "citations" and any direct quotation in "answer" MUST be copied CHARACTER-FOR-CHARACTER VERBATIM from the exact paragraph whose ID you cite. Do not paraphrase inside quotes or merge sentences across different paragraph IDs.
3. Cite paragraph IDs inline in the answer using brackets, e.g. [CW-V1-004-P0012].
4. Return ONLY valid JSON matching the requested schema (no extra commentary outside JSON)."""


def discover_tinker_models() -> list[str]:
    """Query Tinker SDK for exact supported model names."""
    try:
        import tinker

        sc = tinker.ServiceClient()
        caps = sc.get_server_capabilities()
        models = [m.model_name for m in caps.supported_models]
        return models
    except Exception as exc:
        print(f"Warning: could not query tinker SDK capabilities: {exc}")
        return []


def load_corpus_by_doc() -> tuple[list[dict], dict[str, list[dict]]]:
    docs = [json.loads(l) for l in (CANONICAL_DIR / "documents.jsonl").open("r", encoding="utf-8")]
    paras_by_doc: dict[str, list[dict]] = {}
    with (CANONICAL_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            paras_by_doc.setdefault(p["doc_id"], []).append(p)
    return docs, paras_by_doc


def format_paragraphs(paras: list[dict], max_words: int = 1600) -> str:
    lines: list[str] = []
    words = 0
    for p in paras:
        w = p["word_count"]
        if words + w > max_words and lines:
            break
        lines.append(f"[{p['id']}] (Vol. {p['volume']} | {p['title']}) {p['text']}")
        words += w
    return "\n\n".join(lines)


def build_qa_prompt(doc: dict, paras: list[dict]) -> str:
    context = format_paragraphs(paras, max_words=1500)
    return f"""Source document: Volume {doc['volume']} — "{doc['title']}" (type: {doc['section_type']})

CANONICAL PARAGRAPHS:
{context}

Generate 3 distinct, non-trivial scholarly Q&A items grounded ONLY in the paragraphs above:
- Item 1 (bucket: "qa"): A substantive philosophical, textual, or doctrinal question answered with exact analysis and verbatim quotes.
- Item 2 (bucket: "concept_epistle"): Either explain a key Sanskrit/Vedanta concept strictly as Vivekananda uses it here, OR (if this is a letter/historical address) contextualize his rhetorical/historical point.
- Item 3 (bucket: "qa"): A nuanced analytical question requiring synthesis of at least 2 different paragraphs above.

Return a JSON array of 3 objects, each with:
{{
  "bucket": "qa" | "concept_epistle",
  "question": "...",
  "answer": "... including inline [CW-...] citations and verbatim quotes ...",
  "citations": [
    {{"paragraph_id": "CW-...", "quote": "exact verbatim substring of >= 6 words from that paragraph"}}
  ]
}}"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Pass 1: $0 free-tier smoke test.")
    parser.add_argument("--num-docs", type=int, default=10, help="Number of diverse docs to sample.")
    parser.add_argument("--model", type=str, default=FREE_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    models = discover_tinker_models()
    if models:
        (OUT_DIR / "supported_models.json").write_text(json.dumps(models, indent=2), encoding="utf-8")
        print(f"Tinker SDK reports {len(models)} supported models.")
        for m in models:
            if any(k in m.lower() for k in ["inkling", "deepseek", "glm", "nemotron", "kimi", "qwen3.6", "qwen3.8"]):
                print("  -", m)

    docs, paras_by_doc = load_corpus_by_doc()
    rng = random.Random(args.seed)

    # Pick diverse substantive docs across Volumes 1-9
    eligible = [d for d in docs if d["word_count"] >= 350 and d["section_type"] != "editorial"]
    by_vol: dict[int, list[dict]] = {}
    for d in eligible:
        by_vol.setdefault(int(d["volume"]), []).append(d)

    selected: list[dict] = []
    for vol in range(1, 10):
        cand = by_vol.get(vol, [])
        if cand:
            selected.append(rng.choice(cand))
    while len(selected) < args.num_docs and eligible:
        pick = rng.choice(eligible)
        if pick not in selected:
            selected.append(pick)
    selected = selected[: args.num_docs]

    client = make_openai_client()
    tracker = CostTracker("pass1_smoke", max_budget_usd=0.50)
    verifier = CorpusVerifier()

    all_rows: list[dict] = []
    passed_rows: list[dict] = []
    failed_rows: list[dict] = []

    for idx, doc in enumerate(selected, start=1):
        paras = paras_by_doc.get(doc["doc_id"], [])
        if not paras:
            continue
        user_prompt = build_qa_prompt(doc, paras)
        try:
            payload, _ = chat_json(
                client=client,
                tracker=tracker,
                model=args.model,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.3,
                max_tokens=4096,
                reasoning_effort="low",
            )
            items = payload if isinstance(payload, list) else payload.get("items", [payload])
        except Exception as exc:
            print(f"[{idx}/{len(selected)}] Generation error on {doc['doc_id']}: {exc}")
            continue

        doc_pass = 0
        for item in items:
            if not isinstance(item, dict):
                continue
            item["source_doc_id"] = doc["doc_id"]
            item["source_volume"] = doc["volume"]
            item["generator_model"] = args.model
            audit = verifier.audit_row(item)
            item["audit"] = {
                "passed": audit.passed,
                "score": audit.score,
                "valid_citations": audit.valid_citations,
                "verified_quotes": audit.verified_quotes,
                "errors": audit.errors,
            }
            all_rows.append(item)
            if audit.passed:
                passed_rows.append(item)
                doc_pass += 1
            else:
                failed_rows.append(item)
        print(f"[{idx}/{len(selected)}] {doc['doc_id']} ({doc['title'][:40]}): {doc_pass}/{len(items)} passed")

    pass_rate = (len(passed_rows) / len(all_rows) * 100.0) if all_rows else 0.0
    summary = {
        "model": args.model,
        "docs_tested": len(selected),
        "total_generated": len(all_rows),
        "passed": len(passed_rows),
        "failed": len(failed_rows),
        "verbatim_pass_rate_pct": round(pass_rate, 2),
        "cost": tracker.summary(),
    }

    (OUT_DIR / "all_rows.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "passed_rows.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in passed_rows) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "failed_rows.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in failed_rows) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== PASS 1 SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
