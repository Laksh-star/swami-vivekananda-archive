"""Deterministic verbatim-citation and anti-hallucination verifier for the Complete Works corpus.

Indexes data/canonical/corpus.jsonl into a local SQLite + FTS5 database (data/canonical/corpus.db)
so any generated dataset row or RL rollout can be audited in milliseconds.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "canonical" / "corpus.jsonl"
DB_PATH = ROOT / "data" / "canonical" / "corpus.db"

CITE_ID_RE = re.compile(r"CW-V[1-9]-\d{3}-P\d{4}")
# Match ALL balanced quoted spans left-to-right (even short ones) so quote open/close parity never desyncs!
QUOTE_SPAN_RE = re.compile(r'"([^"\\]*(?:\\.[^"\\]*)*)"|“([^”]*)”')


def normalize_for_match(text: str) -> str:
    """Normalize quotes, dashes, diacritics-preserved lowercase, and whitespace for exact substring checks."""
    text = unicodedata.normalize("NFKC", text).lower()
    # Fold diacritics only for secondary fallback; keep primary exact first
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2014", "-").replace("\u2013", "-")
    text = re.sub(r"[^a-z0-9\u00c0-\u024f\u1e00-\u1eff\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def strip_diacritics(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def match_quote_in_text(quote: str, para_text: str) -> bool:
    """Verify quote appears verbatim (allowing '...' ellipsis splits in order) inside para_text."""
    # Split on ellipsis
    raw_segments = re.split(r"\.\.\.|\u2026", quote)
    segments = [normalize_for_match(s) for s in raw_segments if len(normalize_for_match(s).split()) >= 2]
    if not segments:
        norm_q = normalize_for_match(quote)
        if len(norm_q) < 12:
            return False
        segments = [norm_q]

    norm_para = normalize_for_match(para_text)
    pos = 0
    all_found = True
    for seg in segments:
        idx = norm_para.find(seg, pos)
        if idx == -1:
            all_found = False
            break
        pos = idx + len(seg)
    if all_found:
        return True

    # Fallback: diacritic-folded exact match (e.g., Maya vs Māyā)
    folded_para = strip_diacritics(norm_para)
    pos = 0
    for seg in segments:
        fseg = strip_diacritics(seg)
        idx = folded_para.find(fseg, pos)
        if idx == -1:
            return False
        pos = idx + len(fseg)
    return True


def build_db(corpus_path: Path = CORPUS_PATH, db_path: Path = DB_PATH) -> None:
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE paragraphs (
            id TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL,
            volume INTEGER NOT NULL,
            section_type TEXT NOT NULL,
            title TEXT NOT NULL,
            path TEXT NOT NULL,
            text TEXT NOT NULL,
            norm_text TEXT NOT NULL
        )
        """
    )
    cur.execute("CREATE INDEX idx_doc_id ON paragraphs(doc_id)")
    cur.execute("CREATE INDEX idx_volume ON paragraphs(volume)")
    cur.execute(
        """
        CREATE VIRTUAL TABLE paragraphs_fts USING fts5(
            id UNINDEXED,
            norm_text,
            tokenize='unicode61'
        )
        """
    )

    rows = []
    fts_rows = []
    with corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            nt = strip_diacritics(normalize_for_match(rec["text"]))
            rows.append(
                (
                    rec["id"],
                    rec["doc_id"],
                    int(rec["volume"]),
                    rec["section_type"],
                    rec["title"],
                    rec["path"],
                    rec["text"],
                    nt,
                )
            )
            fts_rows.append((rec["id"], nt))

    cur.executemany("INSERT INTO paragraphs VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    cur.executemany("INSERT INTO paragraphs_fts VALUES (?, ?)", fts_rows)
    conn.commit()
    conn.close()
    print(f"Built SQLite verifier DB at {db_path} with {len(rows)} paragraphs.")


@dataclass
class RowAudit:
    passed: bool
    score: float
    valid_citations: int = 0
    invalid_citations: list[str] = field(default_factory=list)
    verified_quotes: int = 0
    failed_quotes: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class CorpusVerifier:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        if not db_path.exists():
            build_db(CORPUS_PATH, db_path)
        self.db_path = db_path
        self._local = threading.local()

    @property
    def conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            # Open in immutable read-only URI mode so SQLite works on read-only serverless filesystems (e.g. Vercel)
            uri = f"file:{self.db_path}?mode=ro&immutable=1"
            c = sqlite3.connect(uri, uri=True)
            c.row_factory = sqlite3.Row
            self._local.conn = c
        return c

    def get_paragraph(self, pid: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM paragraphs WHERE id = ?", (pid,)).fetchone()
        return dict(row) if row else None

    def verify_quote_in_paragraph(self, pid: str, quote: str) -> bool:
        para = self.get_paragraph(pid)
        if not para:
            return False
        return match_quote_in_text(quote, para["text"])

    def find_quote_anywhere(self, quote: str, limit: int = 5) -> list[str]:
        """Check whether a quote exists verbatim anywhere in the 9-volume corpus."""
        norm_q = strip_diacritics(normalize_for_match(quote))
        tokens = [t for t in norm_q.split() if len(t) >= 3]
        if len(tokens) < 3:
            return []
        # Pick up to 6 longest/rarest tokens for FTS5 prefilter
        query_terms = sorted(set(tokens), key=len, reverse=True)[:6]
        fts_query = " AND ".join(f'"{t}"' for t in query_terms)
        try:
            candidates = self.conn.execute(
                "SELECT p.id, p.text FROM paragraphs_fts f JOIN paragraphs p ON p.id = f.id "
                "WHERE paragraphs_fts MATCH ? LIMIT 40",
                (fts_query,),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        matches = [c["id"] for c in candidates if match_quote_in_text(quote, c["text"])]
        return matches[:limit]

    def audit_row(self, row: dict) -> RowAudit:
        """Audit a structured dataset item containing question, answer, citations, and optional quotes."""
        errors: list[str] = []
        bucket = row.get("bucket", "qa")
        answer = (row.get("answer") or "").strip()
        question = (row.get("question") or "").strip()
        citations = row.get("citations") or []

        if len(question) < 15:
            errors.append("Question too short (<15 chars).")
        if len(answer) < 40:
            errors.append("Answer too short (<40 chars).")

        # Extract all CW-V... IDs mentioned in answer and citations array
        cited_ids_in_answer = set(CITE_ID_RE.findall(answer))
        structured_ids: list[str] = []
        valid_citations = 0
        invalid_citations: list[str] = []
        verified_quotes = 0
        failed_quotes: list[str] = []

        for c in citations:
            if not isinstance(c, dict):
                errors.append("Citation entry is not a dict.")
                continue
            cid = str(c.get("paragraph_id", "")).strip()
            quote = str(c.get("quote", "")).strip()
            structured_ids.append(cid)
            para = self.get_paragraph(cid)
            if not para:
                invalid_citations.append(cid)
                errors.append(f"Non-existent paragraph_id: {cid}")
                continue
            valid_citations += 1
            if quote:
                if match_quote_in_text(quote, para["text"]):
                    verified_quotes += 1
                else:
                    failed_quotes.append(f"{cid}: {quote[:80]}")
                    errors.append(f"Quote mismatch for {cid}: '{quote[:80]}'")

        # Check every CW-V ID mentioned in prose exists in corpus
        for cid in cited_ids_in_answer:
            if not self.get_paragraph(cid):
                invalid_citations.append(cid)
                errors.append(f"Answer cites non-existent ID: {cid}")

        # Bucket-specific rules
        is_unverified_trap = bool(row.get("is_unverified_quote_trap", False))
        if bucket == "fact_check" and is_unverified_trap:
            # Must explicitly flag as not found / unverified / misattributed, and NOT fabricate a citation for the fake quote
            low_ans = answer.lower()
            if not any(
                k in low_ans
                for k in [
                    "not found",
                    "does not appear",
                    "cannot be verified",
                    "unverified",
                    "misattributed",
                    "no verbatim match",
                    "not in the complete works",
                ]
            ):
                errors.append("Unverified-quote trap answer does not clearly state the quote is not found/unverified.")
            # Verify the trap quote genuinely does NOT exist verbatim in the corpus
            trap_quote = str(row.get("tested_quote") or "").strip()
            if trap_quote and self.find_quote_anywhere(trap_quote):
                errors.append(f"Trap quote actually exists verbatim in corpus: {trap_quote[:60]}")
        else:
            if valid_citations == 0:
                errors.append("Non-trap row has zero valid corpus citations.")
            if verified_quotes == 0:
                errors.append("Non-trap row has zero verbatim-verified quotes.")
            if bucket == "cross_volume":
                vols = {
                    self.get_paragraph(cid)["volume"]
                    for cid in structured_ids
                    if self.get_paragraph(cid) is not None
                }
                if len(vols) < 2:
                    errors.append(f"Cross-volume synthesis row cites only {len(vols)} volume(s); need >=2.")

            # Also audit any long direct quotes inside the answer prose against the cited paragraphs
            cited_para_texts = [
                self.get_paragraph(cid)["text"]
                for cid in (set(structured_ids) | cited_ids_in_answer)
                if self.get_paragraph(cid) is not None
            ]
            for m in QUOTE_SPAN_RE.finditer(answer):
                qspan = (m.group(1) or m.group(2) or "").strip()
                if len(qspan.split()) < 5:
                    continue
                if not any(match_quote_in_text(qspan, pt) for pt in cited_para_texts):
                    # Allow if it's quoting the user's fake quote in a fact_check row
                    if bucket == "fact_check":
                        continue
                    failed_quotes.append(f"prose: {qspan[:80]}")
                    errors.append(f"Unverified inline quote in answer: '{qspan[:80]}'")

        passed = len(errors) == 0
        # Continuous score for RL / DPO ranking
        score = 1.0 if passed else max(0.0, 1.0 - 0.35 * len(errors))
        if invalid_citations or failed_quotes:
            score = min(score, 0.0)
        return RowAudit(
            passed=passed,
            score=score,
            valid_citations=valid_citations,
            invalid_citations=invalid_citations,
            verified_quotes=verified_quotes,
            failed_quotes=failed_quotes,
            errors=errors,
        )


if __name__ == "__main__":
    build_db()
    v = CorpusVerifier()
    sample = v.conn.execute("SELECT id, text FROM paragraphs WHERE length(text) > 120 LIMIT 1").fetchone()
    if sample:
        snippet = " ".join(sample["text"].split()[:10])
        ok = v.verify_quote_in_paragraph(sample["id"], snippet)
        found = v.find_quote_anywhere(snippet)
        print(f"Self-test on {sample['id']}: exact_match={ok}, fts_found={found[:3]}")
