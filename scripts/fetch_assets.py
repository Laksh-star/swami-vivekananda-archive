"""Ensure prebuilt SQLite FTS5 corpus.db and concept_graph.json exist (used during Vercel builds)."""

from __future__ import annotations

import gzip
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF_BASE = "https://huggingface.co/datasets/Laksh99/vivekananda-complete-works-verified/resolve/main/assets"

TARGETS = [
    (f"{HF_BASE}/corpus.db.gz", ROOT / "data" / "canonical" / "corpus.db"),
    (f"{HF_BASE}/concept_graph.json.gz", ROOT / "data" / "passes" / "pass2_index" / "concept_graph.json"),
]


def main() -> None:
    for url, dest in TARGETS:
        if dest.exists() and dest.stat().st_size > 10_000:
            print(f"[fetch_assets] Already present: {dest} ({dest.stat().st_size:,} bytes)")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        gz_path = dest.with_suffix(dest.suffix + ".gz")
        print(f"[fetch_assets] Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, gz_path)
        with gzip.open(gz_path, "rb") as fin, dest.open("wb") as fout:
            shutil.copyfileobj(fin, fout)
        gz_path.unlink(missing_ok=True)
        print(f"[fetch_assets] Ready: {dest} ({dest.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
