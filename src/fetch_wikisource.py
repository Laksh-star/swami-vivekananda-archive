"""Fast, polite batch fetcher for all 9 volumes of The Complete Works of Swami Vivekananda
from English Wikisource.

Uses MediaWiki batch `action=query&prop=revisions&rvprop=content` (50 pageids per request ->
all ~1,367 pages across Volumes 1-9 download in ~28 HTTP requests in ~15 seconds!).
Falls back to `action=parse` ONLY for pages that use ProofreadPage `<pages .../>` transclusion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import httpx
from tqdm import tqdm

API_URL = "https://en.wikisource.org/w/api.php"
USER_AGENT = "VivekanandaCorpusBuilder/0.2 (research dataset; batch API; respectful rate limit)"
PREFIX = "The Complete Works of Swami Vivekananda/Volume "

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
WIKI_DIR = RAW_DIR / "wikitext"
INDEX_FILE = RAW_DIR / "wikisource_pages.json"


def make_client() -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": USER_AGENT},
        timeout=httpx.Timeout(45.0),
        follow_redirects=True,
    )


def enumerate_pages(client: httpx.Client, volumes: list[int] | None = None) -> list[dict]:
    pages: list[dict] = []
    target_vols = volumes or list(range(1, 10))
    for vol in target_vols:
        prefix = f"{PREFIX}{vol}/"
        apcontinue: str | None = None
        while True:
            params: dict[str, str | int] = {
                "action": "query",
                "list": "allpages",
                "apprefix": prefix,
                "apfilterredir": "nonredirects",
                "aplimit": 500,
                "format": "json",
                "formatversion": 2,
            }
            if apcontinue:
                params["apcontinue"] = apcontinue
            resp = client.get(API_URL, params=params)
            resp.raise_for_status()
            data = resp.json()
            for item in data.get("query", {}).get("allpages", []):
                item["volume"] = vol
                pages.append(item)
            apcontinue = data.get("continue", {}).get("apcontinue")
            if not apcontinue:
                break
            time.sleep(0.15)
    return pages


def cache_path(pageid: int, title: str) -> Path:
    h = hashlib.sha1(title.encode("utf-8")).hexdigest()[:10]
    return WIKI_DIR / f"{pageid}_{h}.json"


def fetch_parse_html(client: httpx.Client, pageid: int) -> str:
    for attempt in range(5):
        resp = client.get(
            API_URL,
            params={
                "action": "parse",
                "pageid": pageid,
                "prop": "text",
                "disableeditsection": 1,
                "disabletoc": 1,
                "format": "json",
                "formatversion": 2,
            },
        )
        if resp.status_code == 429:
            time.sleep(2.5 * (attempt + 1))
            continue
        resp.raise_for_status()
        data = resp.json()
        return data.get("parse", {}).get("text", "")
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-fetch all 9 volumes from English Wikisource.")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--refresh-index", action="store_true")
    args = parser.parse_args()

    WIKI_DIR.mkdir(parents=True, exist_ok=True)

    with make_client() as client:
        if INDEX_FILE.exists() and not args.refresh_index:
            pages = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
            print(f"Loaded {len(pages)} pages from {INDEX_FILE}")
        else:
            pages = enumerate_pages(client)
            INDEX_FILE.write_text(json.dumps(pages, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Discovered {len(pages)} pages across volumes 1-9")

        by_id = {int(p["pageid"]): p for p in pages}
        todo = [p for p in pages if not cache_path(int(p["pageid"]), p["title"]).exists()]
        print(f"Already cached: {len(pages) - len(todo)} | To fetch: {len(todo)}")

        fetched = 0
        transcluded_fallbacks = 0
        errors = 0

        for start in tqdm(range(0, len(todo), args.batch_size), desc="Batch fetching wikitext"):
            chunk = todo[start : start + args.batch_size]
            pids = "|".join(str(p["pageid"]) for p in chunk)
            resp_data = None
            for attempt in range(5):
                try:
                    resp = client.get(
                        API_URL,
                        params={
                            "action": "query",
                            "pageids": pids,
                            "prop": "revisions",
                            "rvprop": "content",
                            "rvslots": "main",
                            "format": "json",
                            "formatversion": 2,
                        },
                    )
                    if resp.status_code in (429, 500, 502, 503, 504):
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    resp.raise_for_status()
                    resp_data = resp.json()
                    break
                except Exception:
                    time.sleep(2.0 * (attempt + 1))

            if not resp_data:
                errors += len(chunk)
                continue

            for pdata in resp_data.get("query", {}).get("pages", []):
                pid = int(pdata["pageid"])
                meta = by_id.get(pid)
                if not meta:
                    continue
                revs = pdata.get("revisions") or []
                wikitext = revs[0].get("slots", {}).get("main", {}).get("content", "") if revs else ""
                html = ""
                if "<pages" in wikitext.lower() and len(wikitext) < 1200:
                    html = fetch_parse_html(client, pid)
                    transcluded_fallbacks += 1
                    time.sleep(0.4)

                rec = {
                    "pageid": pid,
                    "volume": int(meta["volume"]),
                    "title": meta["title"],
                    "wikitext": wikitext,
                    "html": html,
                }
                out_p = cache_path(pid, meta["title"])
                tmp = out_p.with_suffix(".tmp")
                tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
                tmp.replace(out_p)
                fetched += 1

            time.sleep(0.25)

    print(
        f"Done! fetched={fetched}, transcluded_html_fallbacks={transcluded_fallbacks}, errors={errors}, "
        f"total_cached={len(list(WIKI_DIR.glob('*.json')))}"
    )


if __name__ == "__main__":
    main()
