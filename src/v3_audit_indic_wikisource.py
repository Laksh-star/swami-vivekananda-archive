"""Audit Indian-language Wikisource editions for public-domain Swami Vivekananda works.

Queries the official MediaWiki API on bn, hi, ta, te, kn, ml, mr, gu Wikisource
and saves a structured coverage report to data/passes/v3_indic/wikisource_audit.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "passes" / "v3_indic"
OUT_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "SwamiVivekanandaArchive/3.0 (https://swami-vivekananda-archive.vercel.app; scholarly public-domain audit)"}

SEARCH_QUERIES: dict[str, dict[str, Any]] = {
    "bn": {
        "name": "Bengali",
        "wiki": "bn.wikisource.org",
        "queries": ["স্বামী বিবেকানন্দের বাণী ও রচনা", "বিবেকানন্দ"],
        "prefix": "স্বামী বিবেকানন্দের বাণী ও রচনা/",
    },
    "hi": {
        "name": "Hindi",
        "wiki": "hi.wikisource.org",
        "queries": ["विवेकानन्द साहित्य", "स्वामी विवेकानन्द", "विवेकानंद"],
        "prefix": "विवेकानन्द साहित्य/",
    },
    "ta": {
        "name": "Tamil",
        "wiki": "ta.wikisource.org",
        "queries": ["விவேகானந்தர்", "சுவாமி விவேகானந்தர்"],
        "prefix": "",
    },
    "te": {
        "name": "Telugu",
        "wiki": "te.wikisource.org",
        "queries": ["వివేకానంద", "స్వామి వివేకానంద"],
        "prefix": "",
    },
    "kn": {
        "name": "Kannada",
        "wiki": "kn.wikisource.org",
        "queries": ["ವಿವೇಕಾನಂದ", "ಸ್ವಾಮಿ ವಿವೇಕಾನಂದ"],
        "prefix": "",
    },
    "ml": {
        "name": "Malayalam",
        "wiki": "ml.wikisource.org",
        "queries": ["വിവേകാനന്ദൻ", "സ്വാമി വിവേകാനന്ദൻ", "വിവേകാനന്ദ"],
        "prefix": "",
    },
    "mr": {
        "name": "Marathi",
        "wiki": "mr.wikisource.org",
        "queries": ["विवेकानंद", "स्वामी विवेकानंद"],
        "prefix": "",
    },
    "gu": {
        "name": "Gujarati",
        "wiki": "gu.wikisource.org",
        "queries": ["વિવેકાનંદ", "સ્વામી વિવેકાનંદ"],
        "prefix": "",
    },
}


def audit_wiki(client: httpx.Client, code: str, cfg: dict[str, Any]) -> dict[str, Any]:
    api = f"https://{cfg['wiki']}/w/api.php"
    best_total = 0
    best_query = ""
    sample_titles: list[str] = []
    prefix_pages: list[str] = []

    for q in cfg["queries"]:
        try:
            r = client.get(
                api,
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": q,
                    "srnamespace": 0,
                    "srlimit": 15,
                    "format": "json",
                },
            )
            r.raise_for_status()
            data = r.json().get("query", {})
            total = int(data.get("searchinfo", {}).get("totalhits", 0))
            titles = [s["title"] for s in data.get("search", [])]
            if total > best_total:
                best_total = total
                best_query = q
                sample_titles = titles[:10]
        except Exception as e:
            print(f"  [{code}] search error ({q}): {e}")
        time.sleep(0.25)

    if cfg.get("prefix"):
        try:
            apcontinue = None
            while len(prefix_pages) < 1500:
                params = {
                    "action": "query",
                    "list": "allpages",
                    "apprefix": cfg["prefix"],
                    "apnamespace": 0,
                    "aplimit": 500,
                    "format": "json",
                }
                if apcontinue:
                    params["apcontinue"] = apcontinue
                r = client.get(api, params=params)
                r.raise_for_status()
                d = r.json()
                batch = [p["title"] for p in d.get("query", {}).get("allpages", [])]
                prefix_pages.extend(batch)
                apcontinue = d.get("continue", {}).get("apcontinue")
                if not apcontinue:
                    break
                time.sleep(0.2)
        except Exception as e:
            print(f"  [{code}] prefix error: {e}")

    return {
        "code": code,
        "name": cfg["name"],
        "wiki": cfg["wiki"],
        "best_query": best_query,
        "search_total_hits": best_total,
        "prefix": cfg.get("prefix", ""),
        "prefix_subpage_count": len(prefix_pages),
        "sample_titles": sample_titles[:8],
        "sample_prefix_titles": prefix_pages[:8],
    }


def main() -> None:
    report: dict[str, Any] = {"audited_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "languages": {}}
    with httpx.Client(headers=HEADERS, timeout=25.0, follow_redirects=True) as client:
        for code, cfg in SEARCH_QUERIES.items():
            res = audit_wiki(client, code, cfg)
            report["languages"][code] = res
            print(
                f"[{code} · {cfg['name']:10s}] hits={res['search_total_hits']:5d} | "
                f"prefix_pages={res['prefix_subpage_count']:4d} | samples={res['sample_titles'][:3]}"
            )
    out_path = OUT_DIR / "wikisource_audit.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved audit report -> {out_path}")


if __name__ == "__main__":
    main()
