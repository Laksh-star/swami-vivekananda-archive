"""Build v2 Hard-Mode Benchmarks & Training Mixture (local CPU, $0):

1. noisy_retrieval_bench.jsonl  (500 held-out questions, each buried in 10 FTS5 distractor paragraphs from other docs/volumes)
2. closed_book_bench.jsonl      (500 held-out questions with ZERO pasted context — tests corpus recall & zero-fabricated-quote discipline)
3. v2_train_mix.jsonl           (Noisy-retrieval + Closed-book training examples built strictly from sft_verified — ZERO benchmark leakage!)
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from tqdm import tqdm

from verifier import CorpusVerifier, normalize_for_match, strip_diacritics

ROOT = Path(__file__).resolve().parents[1]
PASS4_DIR = ROOT / "data" / "passes" / "pass4_dpo_bench"
OUT_DIR = ROOT / "data" / "passes" / "v2_hard_mode"

STOPWORDS = {
    "what", "does", "swami", "vivekananda", "about", "with", "that", "this", "from", "have",
    "which", "their", "there", "these", "those", "between", "through", "where", "when", "whom",
    "explain", "contrast", "compare", "according", "complete", "works", "quote", "following",
    "whether", "verify", "written", "wrote", "said", "actually", "meaning", "concept", "passage",
}


def retrieve_hard_distractors(
    verifier: CorpusVerifier,
    query: str,
    exclude_ids: set[str],
    exclude_docs: set[str],
    k: int = 10,
    rng: random.Random | None = None,
) -> list[dict]:
    """Pull k topically similar distractor paragraphs from OTHER documents via FTS5."""
    norm_q = strip_diacritics(normalize_for_match(query))
    toks = [t for t in norm_q.split() if len(t) >= 4 and t not in STOPWORDS]
    toks = sorted(set(toks), key=len, reverse=True)[:8]

    candidates: list[dict] = []
    seen = set(exclude_ids)

    if toks:
        fts_q = " OR ".join(f'"{t}"' for t in toks)
        try:
            rows = verifier.conn.execute(
                "SELECT p.id, p.doc_id, p.volume, p.title, p.text "
                "FROM paragraphs_fts f JOIN paragraphs p ON p.id = f.id "
                "WHERE paragraphs_fts MATCH ? AND length(p.text) BETWEEN 140 AND 1400 "
                "ORDER BY bm25(paragraphs_fts) LIMIT 60",
                (fts_q,),
            ).fetchall()
            for r in rows:
                d = dict(r)
                if d["id"] in seen or d["doc_id"] in exclude_docs:
                    continue
                seen.add(d["id"])
                candidates.append(d)
                if len(candidates) >= k:
                    break
        except Exception:
            pass

    # Backfill if FTS returned fewer than k
    if len(candidates) < k:
        rows = verifier.conn.execute(
            "SELECT id, doc_id, volume, title, text FROM paragraphs "
            "WHERE length(text) BETWEEN 180 AND 1000 ORDER BY RANDOM() LIMIT ?",
            (k * 3,),
        ).fetchall()
        for r in rows:
            d = dict(r)
            if d["id"] in seen or d["doc_id"] in exclude_docs:
                continue
            seen.add(d["id"])
            candidates.append(d)
            if len(candidates) >= k:
                break

    return candidates[:k]


def build_noisy_row(row: dict, verifier: CorpusVerifier, num_distractors: int, rng: random.Random) -> dict:
    gold_paras = list(row.get("context_passages") or [])
    gold_ids = {p["id"] for p in gold_paras}
    gold_docs = {p["id"].rsplit("-P", 1)[0] for p in gold_paras}

    query_text = f"{row.get('question', '')} {row.get('tested_quote') or ''}"
    distractors = retrieve_hard_distractors(
        verifier=verifier,
        query=query_text,
        exclude_ids=gold_ids,
        exclude_docs=gold_docs,
        k=num_distractors,
        rng=rng,
    )

    haystack = [
        {"id": p["id"], "volume": p["volume"], "title": p["title"], "text": p["text"]}
        for p in gold_paras
    ] + [
        {"id": d["id"], "volume": d["volume"], "title": d["title"], "text": d["text"]}
        for d in distractors
    ]
    rng.shuffle(haystack)

    out = dict(row)
    out["eval_mode"] = "noisy_retrieval"
    out["gold_paragraph_ids"] = sorted(gold_ids)
    out["distractor_paragraph_ids"] = [d["id"] for d in distractors]
    out["haystack_size"] = len(haystack)
    out["context_passages"] = haystack
    out["context_paragraph_ids"] = [p["id"] for p in haystack]
    return out


def build_closed_book_row(row: dict) -> dict:
    out = dict(row)
    out["eval_mode"] = "closed_book"
    out["gold_paragraph_ids"] = list(row.get("context_paragraph_ids") or [])
    out["context_passages"] = []
    out["context_paragraph_ids"] = []
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    verifier = CorpusVerifier()
    rng = random.Random(2026)

    sft_rows = [json.loads(l) for l in (PASS4_DIR / "sft_verified.jsonl").open("r", encoding="utf-8") if l.strip()]
    bench_rows = [json.loads(l) for l in (PASS4_DIR / "vivekananda_bench.jsonl").open("r", encoding="utf-8") if l.strip()]

    noisy_bench = [build_noisy_row(r, verifier, num_distractors=10, rng=rng) for r in tqdm(bench_rows, desc="Building noisy_retrieval bench")]
    closed_bench = [build_closed_book_row(r) for r in bench_rows]

    # Build v2 training mixture strictly from sft_verified (ZERO overlap with bench_rows!):
    # - 100% of sft_verified as noisy_retrieval (6-10 distractors -> teaches razor-sharp needle extraction + anti-blending)
    # - + 700 closed-book examples (all fact_check rows + cross-volume/concept recall rows -> teaches corpus memory + zero-fabrication discipline)
    train_mix: list[dict] = []
    for r in tqdm(sft_rows, desc="Building v2 noisy train set"):
        k_dist = rng.choice([6, 8, 10])
        train_mix.append(build_noisy_row(r, verifier, num_distractors=k_dist, rng=rng))

    # Add closed-book training views (prioritize fact_check traps/real + concept_epistle + cross_volume + qa)
    fc_rows = [r for r in sft_rows if r.get("bucket") == "fact_check"]
    other_rows = [r for r in sft_rows if r.get("bucket") != "fact_check"]
    rng.shuffle(other_rows)
    closed_train_src = fc_rows + other_rows[:600]
    for r in closed_train_src:
        train_mix.append(build_closed_book_row(r))

    rng.shuffle(train_mix)

    def _dump(path: Path, items: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    _dump(OUT_DIR / "noisy_retrieval_bench.jsonl", noisy_bench)
    _dump(OUT_DIR / "closed_book_bench.jsonl", closed_bench)
    _dump(OUT_DIR / "v2_train_mix.jsonl", train_mix)

    summary = {
        "noisy_retrieval_bench": len(noisy_bench),
        "avg_haystack_size": round(sum(r["haystack_size"] for r in noisy_bench) / len(noisy_bench), 2),
        "closed_book_bench": len(closed_bench),
        "v2_train_mix_total": len(train_mix),
        "v2_train_noisy": len(sft_rows),
        "v2_train_closed_book": len(closed_train_src),
    }
    (OUT_DIR / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
