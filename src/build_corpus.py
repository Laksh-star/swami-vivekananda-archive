"""Parse cached Wikisource wikitext (and HTML fallbacks) into the canonical 9-volume corpus JSONL.

Produces:
  - data/canonical/documents.jsonl  (1 row per lecture/epistle/chapter/poem)
  - data/canonical/corpus.jsonl     (1 row per canonical paragraph with stable CW-V#-###-P#### ID)
  - data/canonical/manifest.json    (corpus statistics & sanity metrics)
"""

from __future__ import annotations

import hashlib
import html as html_lib
import json
import re
import unicodedata
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
WIKI_DIR = ROOT / "data" / "raw" / "wikitext"
CANONICAL_DIR = ROOT / "data" / "canonical"

# Inline formatting templates whose positional content should be kept
KEEP_CONTENT_TEMPLATES = {
    "c",
    "center",
    "centre",
    "sc",
    "small-caps",
    "smallcaps",
    "smaller",
    "larger",
    "x-larger",
    "xx-larger",
    "fine",
    "block center",
    "block right",
    "right",
    "left",
    "gap",
    "blockquote",
    "quote",
    "verse",
    "poem",
    "italic",
    "i",
    "b",
    "bold",
    "lang",
    "iast",
    "sa",
    "hi",
    "bn",
    "trans",
    "hws",
    "hwe",
    "dropinitial",
    "di",
    "nop",
    "br",
}

DROP_TEMPLATES = {
    "header",
    "header2",
    "textquality",
    "author",
    "defaultsort",
    "commons",
    "wikiquote",
    "wikipedia",
    "footer",
    "smallrefs",
    "reflist",
    "references",
    "rule",
    "dhr",
    "rh",
    "runningheader",
    "running header",
    "pagenum",
    "page",
    "anchor",
    "toc",
    "subpages",
    "navigation",
    "edition",
    "pd-old",
    "pd-us",
    "pd-india",
}


def infer_section_type(rel_path: str, title: str) -> str:
    low = f"{rel_path} {title}".lower()
    if "epistle" in low or "letter" in low:
        return "epistle"
    if any(k in low for k in ["poem", "poems", "song of the sannyasin", "kali the mother"]):
        return "poem"
    if any(k in low for k in ["conversation", "dialogue", "interview", "sayings", "inspired talks"]):
        return "conversation"
    if any(
        k in low
        for k in [
            "karma-yoga",
            "karma yoga",
            "raja-yoga",
            "raja yoga",
            "bhakti-yoga",
            "bhakti yoga",
            "jnana-yoga",
            "jnana yoga",
            "patanjali",
            "aphorism",
        ]
    ):
        return "treatise"
    if any(k in low for k in ["notes of class", "class talks", "notes from lectures"]):
        return "notes"
    if any(k in low for k in ["preface", "introduction", "chronology", "contents", "index", "glossary"]):
        return "editorial"
    return "lecture"


def strip_templates(wikitext: str) -> str:
    """Iteratively resolve innermost {{...}} templates so nested templates are handled cleanly."""
    # Pattern matches innermost {{ ... }} without nested {{ or }}
    pat = re.compile(r"\{\{([^{}]*)\}\}")

    def _replace(m: re.Match) -> str:
        inner = m.group(1).strip()
        if not inner:
            return ""
        parts = inner.split("|")
        name = parts[0].strip().lower()
        if name in DROP_TEMPLATES or name.startswith("#") or name.startswith("header"):
            return ""
        if name in ("br", "dhr", "rule", "nop"):
            return "\n"
        if name in ("gap",):
            return " "
        if name in ("hws", "hwe"):
            # Hyphenated word start/end: {{hws|first|full}} -> keep full on hws, empty on hwe
            if name == "hws" and len(parts) >= 3:
                return parts[2].strip()
            return ""
        if name in ("lang", "iast", "sa", "hi", "bn"):
            # {{lang|sa|Māyā}} -> last positional arg
            pos = [p for p in parts[1:] if "=" not in p]
            return pos[-1].strip() if pos else ""
        if name in ("di", "dropinitial"):
            pos = [p for p in parts[1:] if "=" not in p]
            return pos[0].strip() if pos else ""
        if name in KEEP_CONTENT_TEMPLATES or len(parts) >= 2:
            # Keep positional text args (skip named CSS/style args)
            pos = [p.strip() for p in parts[1:] if "=" not in p and p.strip()]
            if pos and name not in DROP_TEMPLATES:
                # Avoid leaking template metadata if first arg looks like a percentage or filename
                joined = " ".join(pos)
                if re.fullmatch(r"\d+%?", joined):
                    return ""
                return joined
        return ""

    prev = None
    cur = wikitext
    for _ in range(12):
        if cur == prev:
            break
        prev = cur
        cur = pat.sub(_replace, cur)
    # Remove any rare unclosed/stray double braces
    cur = cur.replace("{{", "").replace("}}", "")
    return cur


def clean_wikitext_to_paragraphs(wikitext: str) -> list[str]:
    text = wikitext
    # Remove HTML comments
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    # Remove <ref>...</ref> and <ref .../> footnotes
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.S | re.I)
    text = re.sub(r"<ref[^>]*/\s*>", "", text, flags=re.I)
    # Remove <noinclude>...</noinclude>
    text = re.sub(r"<noinclude>.*?</noinclude>", "", text, flags=re.S | re.I)
    # Remove categories and file/image embeds
    text = re.sub(r"\[\[(?:Category|File|Image):[^\]]+\]\]", "", text, flags=re.I)
    # Strip/resolve templates
    text = strip_templates(text)
    # Convert wikilinks [[Target|Label]] -> Label, [[Target]] -> Target
    text = re.sub(r"\[\[[^\]|]+\|([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    # External links [http://... Label] -> Label
    text = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", text)
    text = re.sub(r"\[https?://\S+\]", "", text)
    # Strip bold/italic wiki ticks
    text = re.sub(r"'{2,5}", "", text)
    # Convert <br/> to newline, strip remaining HTML tags
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"</?(?:p|div|poem|blockquote|center|span|small|big|sub|sup|i|b|em|strong|hr|table|tr|td|th|section|onlyinclude|includeonly)[^>]*>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    text = html_lib.unescape(text)
    text = unicodedata.normalize("NFC", text)
    # Remove wiki heading == Title == lines or turn into clean lines
    text = re.sub(r"^=+\s*(.*?)\s*=+$", r"\n\n\1\n\n", text, flags=re.M)
    # Remove horizontal rules ----
    text = re.sub(r"^-{4,}$", "\n", text, flags=re.M)
    # Remove bracketed scan page numbers like [123]
    text = re.sub(r"\[(?:p\.?\s*)?\d+\]", "", text)

    # Split into paragraphs on blank lines
    raw_blocks = re.split(r"\n\s*\n+", text)
    paras: list[str] = []
    for blk in raw_blocks:
        lines = [re.sub(r"[ \t]+", " ", l).strip() for l in blk.splitlines()]
        lines = [l for l in lines if l and not l.startswith("|") and not l.startswith("!")]
        if not lines:
            continue
        # Join prose lines unless it looks like poetry (multiple short lines)
        avg_len = sum(len(l) for l in lines) / len(lines)
        if len(lines) >= 3 and avg_len < 62:
            cleaned = "\n".join(lines)
        else:
            cleaned = " ".join(lines)
        cleaned = re.sub(r"\s+([,;:.!?])", r"\1", cleaned).strip()
        if len(cleaned) < 20 and not any(c.isalpha() for c in cleaned):
            continue
        if len(cleaned.split()) < 4:
            continue
        if cleaned.lower().startswith(("previous:", "next:", "table of contents")):
            continue
        paras.append(cleaned)
    return paras


def clean_html_to_paragraphs(html: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    root = soup.select_one(".prp-pages-output") or soup.select_one(".mw-parser-output") or soup
    for sel in [".ws-noexport", ".noprint", ".headertemplate", ".footertemplate", ".pagenum", "sup.reference", "style", "script"]:
        for el in root.select(sel):
            el.decompose()
    paras: list[str] = []
    for el in root.find_all(["p", "blockquote"]):
        if el.name == "p" and el.find_parent("blockquote") is not None:
            continue
        txt = unicodedata.normalize("NFC", re.sub(r"\s+", " ", el.get_text(" ", strip=True))).strip()
        if len(txt.split()) >= 4:
            paras.append(txt)
    return paras


def extract_header_hints(wikitext: str, paragraphs: list[str]) -> dict[str, str | None]:
    head = wikitext[:800] + "\n" + "\n".join(paragraphs[:3])
    date_match = re.search(
        r"\b((?:January|February|March|April|May|June|July|August|September|October|November|December|"
        r"Jan\.?|Feb\.?|Mar\.?|Apr\.?|Aug\.?|Sept?\.?|Oct\.?|Nov\.?|Dec\.?)\s+\d{1,2},?\s+18[89]\d|190[012]"
        r"|\b18[89]\d\b|\b190[012]\b)",
        head,
    )
    loc_match = re.search(r"\b(?:Delivered (?:in|at)|At)\s+([A-Z][A-Za-z\s\-]{2,35}?)(?:,|\.|on\b|\()", head)
    recip_match = re.search(r"^(?:To|My dear|Dear)\s+([A-Z][A-Za-z\.\s\-]{1,40}?)(?:,|:|$)", "\n".join(paragraphs[:3]), re.M)
    return {
        "date_hint": date_match.group(0).strip() if date_match else None,
        "location_hint": loc_match.group(1).strip() if loc_match else None,
        "recipient_hint": recip_match.group(1).strip() if recip_match else None,
    }


def is_toc_or_stub(rec: dict, paragraphs: list[str]) -> bool:
    wt = rec.get("wikitext", "")
    total_words = sum(len(p.split()) for p in paragraphs)
    if total_words < 45:
        return True
    # Detect TOC pages full of subpage wikilinks [[/...]]
    subpage_links = len(re.findall(r"\[\[/[^\]]+\]\]", wt))
    if subpage_links >= 4 and total_words < 350:
        return True
    title_low = rec["title"].lower()
    if title_low.endswith(("/contents", "/index", "/table of contents")):
        return True
    return False


def main() -> None:
    CANONICAL_DIR.mkdir(parents=True, exist_ok=True)
    raw_files = sorted(WIKI_DIR.glob("*.json"))
    if not raw_files:
        raise SystemExit(f"No raw wikitext files found in {WIKI_DIR}. Run fetch_wikisource.py first.")

    raw_records = [json.loads(p.read_text(encoding="utf-8")) for p in raw_files]
    raw_records.sort(key=lambda r: (int(r["volume"]), r["title"]))

    docs: list[dict] = []
    paras_out: list[dict] = []
    skipped_toc = 0
    vol_doc_counters: dict[int, int] = {v: 0 for v in range(1, 10)}
    vol_stats: dict[int, dict[str, int]] = {
        v: {"docs": 0, "paragraphs": 0, "words": 0} for v in range(1, 10)
    }

    for rec in raw_records:
        vol = int(rec["volume"])
        full_title: str = rec["title"]
        rel_path = re.sub(r"^The Complete Works of Swami Vivekananda/Volume \d+/", "", full_title)
        short_title = rel_path.split("/")[-1].strip()

        if rec.get("html"):
            paragraphs = clean_html_to_paragraphs(rec["html"])
        else:
            paragraphs = clean_wikitext_to_paragraphs(rec.get("wikitext", ""))

        if is_toc_or_stub(rec, paragraphs):
            skipped_toc += 1
            continue

        vol_doc_counters[vol] += 1
        doc_idx = vol_doc_counters[vol]
        doc_id = f"CW-V{vol}-{doc_idx:03d}"
        section_type = infer_section_type(rel_path, short_title)
        hints = extract_header_hints(rec.get("wikitext", ""), paragraphs)

        doc_para_ids: list[str] = []
        doc_words = 0
        for p_idx, p_text in enumerate(paragraphs, start=1):
            pid = f"{doc_id}-P{p_idx:04d}"
            wcount = len(p_text.split())
            doc_words += wcount
            doc_para_ids.append(pid)
            paras_out.append(
                {
                    "id": pid,
                    "doc_id": doc_id,
                    "volume": vol,
                    "section_type": section_type,
                    "path": rel_path,
                    "title": short_title,
                    "paragraph_index": p_idx,
                    "text": p_text,
                    "word_count": wcount,
                    "char_count": len(p_text),
                    "sha256": hashlib.sha256(p_text.encode("utf-8")).hexdigest()[:16],
                }
            )

        docs.append(
            {
                "doc_id": doc_id,
                "pageid": rec["pageid"],
                "volume": vol,
                "section_type": section_type,
                "path": rel_path,
                "title": short_title,
                "wikisource_title": full_title,
                "date_hint": hints["date_hint"],
                "location_hint": hints["location_hint"],
                "recipient_hint": hints["recipient_hint"],
                "paragraph_count": len(doc_para_ids),
                "word_count": doc_words,
                "paragraph_ids": doc_para_ids,
            }
        )

        vol_stats[vol]["docs"] += 1
        vol_stats[vol]["paragraphs"] += len(doc_para_ids)
        vol_stats[vol]["words"] += doc_words

    with (CANONICAL_DIR / "documents.jsonl").open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    with (CANONICAL_DIR / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for p in paras_out:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    leftover_templates = sum(1 for p in paras_out if "{{" in p["text"] or "}}" in p["text"])
    total_words = sum(v["words"] for v in vol_stats.values())
    section_counts: dict[str, int] = {}
    for d in docs:
        st = d["section_type"]
        section_counts[st] = section_counts.get(st, 0) + 1

    manifest = {
        "source": "English Wikisource — The Complete Works of Swami Vivekananda (Volumes 1-9)",
        "total_raw_pages": len(raw_records),
        "skipped_toc_or_stub_pages": skipped_toc,
        "total_documents": len(docs),
        "total_paragraphs": len(paras_out),
        "total_words": total_words,
        "estimated_tokens": int(total_words * 1.33),
        "leftover_wiki_templates": leftover_templates,
        "section_type_counts": dict(sorted(section_counts.items())),
        "volumes": {str(k): v for k, v in sorted(vol_stats.items())},
    }
    (CANONICAL_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
