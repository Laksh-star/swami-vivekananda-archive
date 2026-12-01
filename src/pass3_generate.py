"""Pass 3: Multi-model verbatim-verified dataset generation across all 4 scholarly buckets.

Buckets:
  1. qa              (~40%): Deep single-document philosophical/historical Q&A
  2. cross_volume    (~25%): Multi-volume thematic synthesis driven by Pass 2 concept graph
  3. fact_check      (~15%): Real-quote verification + misattributed/unverified quote traps
  4. concept_epistle (~20%): Sanskrit/Vedanta concept grounding & epistolary contextualization

Every generated row is audited by CorpusVerifier with 1 automatic error-guided retry.
Failed rows are saved to rejected_candidates.jsonl as hard negatives for Pass 4 DPO mining.
Resumable via deterministic task_id hashes and protected by a hard USD budget cap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from datasketch import MinHash, MinHashLSH
from tqdm import tqdm

from tinker_client import BudgetExceededError, CostTracker, chat_json, make_openai_client
from verifier import CorpusVerifier, normalize_for_match

ROOT = Path(__file__).resolve().parents[1]
CANONICAL_DIR = ROOT / "data" / "canonical"
PASS2_DIR = ROOT / "data" / "passes" / "pass2_index"
OUT_DIR = ROOT / "data" / "passes" / "pass3_generate"

SYSTEM_PROMPT = """You are a rigorous scholar building a benchmark-grade, citation-verified dataset on The Complete Works of Swami Vivekananda (9 volumes).

NON-NEGOTIABLE RULES:
1. Scholarly, precise tone only. Zero generic motivational or self-help clichés.
2. Every quote inside "citations" AND every direct quote (>= 5 words) in "answer" MUST appear CHARACTER-FOR-CHARACTER VERBATIM in the exact canonical paragraph ID [CW-V#-###-P####] you cite.
3. Never invent paragraph IDs. Cite IDs inline in "answer" as [CW-V#-###-P####].
4. For unverified/misattributed quote traps, explicitly state that the quote is NOT FOUND verbatim in the Complete Works (do not fabricate a match), and if nearby authentic passages are supplied, contrast them accurately with verbatim citations.
5. Output ONLY valid JSON matching the requested schema."""

# Curated well-known internet/WhatsApp misattributions & synthetic near-miss traps
# (every single one is verified against corpus.db via find_quote_anywhere before use!)
SEED_MISATTRIBUTED_QUOTES = [
    "Talk to yourself once in a day, otherwise you may miss meeting an intelligent person in this world.",
    "Take risks in your life. If you win, you can lead! If you lose, you can guide!",
    "When you are doing any work, do not think of anything beyond. Do it as worship, as the highest worship, and devote your whole life to it for the time being.",
    "Never think there is anything impossible for the soul. It is the greatest heresy to think so.",
    "If money help a man to do good to others, it is of some value; but if not, it is simply a mass of evil.",
    "You have to grow from the inside out. None can teach you, none can make you spiritual.",
    "In a day, when you don't come across any problems, you can be sure that you are travelling in a wrong path.",
    "Fill the brain with high thoughts, highest ideals, place them day and night before you, and out of that will come great work.",
    "The greatest sin is to think yourself weak.",
    "In a conflict between the heart and the brain, follow your heart.",
    "Never say NO, never say 'I cannot', for you are infinite.",
    "The fire that warms us can also consume us; it is not the fault of the fire.",
    "Don't look back—forward, infinite energy, infinite enthusiasm, infinite daring, and infinite patience.",
    "Experience is the only teacher we have. We may talk and reason all our lives, but we shall not understand a word of truth until we experience it ourselves.",
    "Be the hero. Always say, 'I have no fear.' Tell this to everybody—'Have no fear.'",
    "Success is the sum of small efforts repeated day in and day out without faltering.",
    "Silence is the strongest argument against ignorance, and patience is the sword of the wise.",
    "A nation rises not by its wealth of gold, but by the discipline of its youth in silent service.",
    "True meditation begins only when the ambition to appear spiritual has completely vanished.",
    "Modern physics and ancient Vedanta are twin rails leading to the same station of cosmic consciousness.",
    "Every failure is merely the universe testing whether your resolve is worthy of the crown.",
    "Kindness without strength is sentimentality; strength without kindness is tyranny.",
    "Read one page of the Upanishads daily and your mind will never bow to fear or superstition.",
    "Happiness is not found in acquiring possessions but in mastering the restlessness of thought.",
    "An empire built on commerce collapses overnight, while an empire of character endures for millennia.",
    "Do not seek applause from the crowd; seek alignment with the eternal witness within.",
    "When doubt clouds the intellect, return to selfless work and clarity will dawn automatically.",
    "Democracy without spiritual equality is merely the tyranny of numbers disguised as liberty.",
    "The highest form of worship is to feed the hungry and educate the forgotten without expecting gratitude.",
    "Fear is nothing but the shadow cast when the ego turns its back upon the infinite sun.",
    "Build temples of science and libraries of wisdom in every village, for ignorance is the root of bondage.",
    "True renunciation is not fleeing to the forest, but living in the marketplace untouched by greed.",
    "The mind is a restless river; channel it through service and it illuminates an entire civilization.",
    "A single fearless thinker can awaken a sleeping continent faster than ten thousand timid preachers.",
    "Do not argue about God with words; prove the Divine through compassion, courage, and clarity of action.",
    "History remembers not the comfortable scholars, but the restless souls who dared to serve humanity.",
    "Real leadership is the art of lifting others until they no longer need your shadow for shelter.",
    "Patriotism without universal brotherhood quickly degrades into narrow pride and blind hatred.",
    "Every crisis is an invitation from destiny to shed old habits and forge a stronger will.",
    "Science measures the outer universe, while yoga calibrates the instrument that observes it.",
]


def load_resources() -> tuple[list[dict], dict[str, list[dict]], dict[str, Any]]:
    docs = [json.loads(l) for l in (CANONICAL_DIR / "documents.jsonl").open("r", encoding="utf-8")]
    paras_by_doc: dict[str, list[dict]] = {}
    with (CANONICAL_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            paras_by_doc.setdefault(p["doc_id"], []).append(p)
    graph = json.loads((PASS2_DIR / "concept_graph.json").read_text(encoding="utf-8"))
    return docs, paras_by_doc, graph


def make_task_id(kind: str, key: str) -> str:
    return f"{kind}_{hashlib.sha1(key.encode('utf-8')).hexdigest()[:12]}"


def format_para_block(paras: list[dict], max_words: int = 1600) -> str:
    out: list[str] = []
    w = 0
    for p in paras:
        if w + p["word_count"] > max_words and out:
            break
        out.append(f"[{p['id']}] (Vol. {p['volume']} | {p['section_type']} | {p['title']}) {p['text']}")
        w += p["word_count"]
    return "\n\n".join(out)


def build_tasks(
    docs: list[dict],
    paras_by_doc: dict[str, list[dict]],
    graph: dict[str, Any],
    verifier: CorpusVerifier,
    target_tasks: int,
    seed: int = 42,
) -> list[dict]:
    """Construct balanced generation tasks across all 4 buckets (each task yields 2-3 rows)."""
    rng = random.Random(seed)
    tasks: list[dict] = []

    eligible_docs = [d for d in docs if d["word_count"] >= 220 and d["section_type"] != "editorial"]
    rng.shuffle(eligible_docs)

    # Approximate counts: each qa/concept task yields 3 rows, cross_volume yields 2 rows, fact_check yields 2 rows
    n_qa = int(target_tasks * 0.40)
    n_cross = int(target_tasks * 0.25)
    n_concept = int(target_tasks * 0.20)
    n_fact = max(40, target_tasks - n_qa - n_cross - n_concept)

    # 1. Single-doc QA tasks (chunk long docs into non-overlapping windows so whole corpus is covered)
    doc_windows: list[tuple[dict, list[dict], int]] = []
    for d in eligible_docs:
        plist = paras_by_doc.get(d["doc_id"], [])
        if not plist:
            continue
        cur: list[dict] = []
        cw = 0
        win_idx = 0
        for p in plist:
            if cw + p["word_count"] > 1400 and cur:
                doc_windows.append((d, cur, win_idx))
                cur = []
                cw = 0
                win_idx += 1
            cur.append(p)
            cw += p["word_count"]
        if cur and sum(p["word_count"] for p in cur) >= 150:
            doc_windows.append((d, cur, win_idx))

    rng.shuffle(doc_windows)
    for d, win_paras, widx in doc_windows[:n_qa]:
        tasks.append(
            {
                "task_id": make_task_id("qa", f"{d['doc_id']}:{widx}"),
                "bucket": "qa",
                "doc": d,
                "paragraphs": win_paras,
            }
        )

    # 2. Cross-volume synthesis tasks from Pass 2 concept graph
    themes = list(graph.get("theme_clusters", {}).keys())
    cross_added = 0
    attempt_limit = n_cross * 6
    attempts = 0
    while cross_added < n_cross and attempts < attempt_limit and themes:
        attempts += 1
        theme = themes[attempts % len(themes)]
        entries = graph["theme_clusters"][theme]
        by_vol: dict[int, list[dict]] = {}
        for e in entries:
            by_vol.setdefault(int(e["volume"]), []).append(e)
        if len(by_vol) < 2:
            continue
        chosen_vols = rng.sample(list(by_vol.keys()), k=min(3, len(by_vol)))
        picked_paras: list[dict] = []
        for v in chosen_vols:
            e = rng.choice(by_vol[v])
            p = verifier.get_paragraph(e["paragraph_id"])
            if p:
                p_enriched = dict(p)
                p_enriched["word_count"] = len(p["text"].split())
                picked_paras.append(p_enriched)
        if len({p["volume"] for p in picked_paras}) < 2:
            continue
        key = theme + "|" + "|".join(sorted(p["id"] for p in picked_paras))
        tid = make_task_id("cross", key)
        if any(t["task_id"] == tid for t in tasks):
            continue
        tasks.append(
            {
                "task_id": tid,
                "bucket": "cross_volume",
                "theme": theme,
                "paragraphs": picked_paras,
            }
        )
        cross_added += 1

    # 3. Concept & Epistolary Grounding tasks
    # Mix Sanskrit multi-doc term clusters + epistles/conversations
    epistles = [d for d in eligible_docs if d["section_type"] in ("epistle", "conversation", "treatise")]
    term_items = list(graph.get("sanskrit_term_clusters", {}).items())
    rng.shuffle(epistles)
    rng.shuffle(term_items)

    half_concept = n_concept // 2
    for term, entries in term_items[:half_concept]:
        sample_entries = rng.sample(entries, k=min(3, len(entries)))
        picked = []
        for e in sample_entries:
            p = verifier.get_paragraph(e["paragraph_id"])
            if p:
                pe = dict(p)
                pe["word_count"] = len(p["text"].split())
                picked.append(pe)
        if not picked:
            continue
        tasks.append(
            {
                "task_id": make_task_id("concept", term + "|" + "|".join(p["id"] for p in picked)),
                "bucket": "concept_epistle",
                "subkind": "sanskrit_term",
                "term": term,
                "paragraphs": picked,
            }
        )

    for d in epistles[: n_concept - half_concept]:
        plist = paras_by_doc.get(d["doc_id"], [])[:12]
        if not plist:
            continue
        tasks.append(
            {
                "task_id": make_task_id("epistle", d["doc_id"]),
                "bucket": "concept_epistle",
                "subkind": "epistle_context",
                "doc": d,
                "paragraphs": plist,
            }
        )

    # 4. Fact-check & Misattribution tasks (50% genuine verbatim quotes, 50% verified-absent traps!)
    # 4a. Verify which seed misattributions are genuinely NOT verbatim in corpus
    confirmed_traps: list[str] = []
    for q in SEED_MISATTRIBUTED_QUOTES:
        if not verifier.find_quote_anywhere(q):
            confirmed_traps.append(q)

    # Also build mutated/altered traps from real paragraphs (Guaranteed NOT verbatim!)
    real_quote_pool: list[dict] = []
    for d, win_paras, _ in doc_windows[n_qa : n_qa + n_fact * 2] or doc_windows[: n_fact * 2]:
        for p in win_paras:
            if 25 <= p["word_count"] <= 140:
                real_quote_pool.append(p)
    rng.shuffle(real_quote_pool)

    half_fact = n_fact // 2
    # Verified real quote tasks
    for idx, p in enumerate(real_quote_pool[:half_fact]):
        # Extract 1-2 clean sentences from paragraph as verified real quote
        sents = [s.strip() for s in p["text"].replace("\n", " ").split(". ") if len(s.split()) >= 8]
        if not sents:
            continue
        real_q = sents[0].rstrip(".") + "."
        if not verifier.verify_quote_in_paragraph(p["id"], real_q):
            continue
        tasks.append(
            {
                "task_id": make_task_id("fc_real", f"{p['id']}:{idx}"),
                "bucket": "fact_check",
                "is_unverified_quote_trap": False,
                "tested_quote": real_q,
                "paragraphs": [p],
            }
        )

    # Verified-absent trap tasks (using confirmed seed traps + LLM-paraphrased/altered traps checked against DB)
    for idx in range(n_fact - half_fact):
        if idx < len(confirmed_traps):
            trap_q = confirmed_traps[idx]
            # Find nearest FTS passages for helpful contrast
            tokens = [t for t in normalize_for_match(trap_q).split() if len(t) >= 5][:3]
            near_paras: list[dict] = []
            if tokens:
                try:
                    rows = verifier.conn.execute(
                        "SELECT p.* FROM paragraphs_fts f JOIN paragraphs p ON p.id = f.id "
                        "WHERE paragraphs_fts MATCH ? LIMIT 2",
                        (" OR ".join(f'"{t}"' for t in tokens),),
                    ).fetchall()
                    for r in rows:
                        d_r = dict(r)
                        d_r["word_count"] = len(d_r["text"].split())
                        near_paras.append(d_r)
                except Exception:
                    pass
            tasks.append(
                {
                    "task_id": make_task_id("fc_trap_seed", f"{idx}:{trap_q[:40]}"),
                    "bucket": "fact_check",
                    "is_unverified_quote_trap": True,
                    "tested_quote": trap_q,
                    "paragraphs": near_paras,
                }
            )
        else:
            # Generate a deterministic blended/altered fake quote from a real paragraph & verify absence
            src_p = real_quote_pool[(half_fact + idx) % max(1, len(real_quote_pool))]
            tasks.append(
                {
                    "task_id": make_task_id("fc_trap_synth", f"{src_p['id']}:{idx}"),
                    "bucket": "fact_check",
                    "is_unverified_quote_trap": True,
                    "tested_quote": None,  # Prompt asks model to invent a plausible misattributed modern quote inspired by theme, then verifier confirms absence!
                    "paragraphs": [src_p],
                }
            )

    rng.shuffle(tasks)
    return tasks


def build_user_prompt(task: dict) -> str:
    bucket = task["bucket"]
    ctx = format_para_block(task.get("paragraphs") or [], max_words=1700)

    if bucket == "qa":
        return f"""CANONICAL PASSAGES:
{ctx}

Generate 3 distinct, high-difficulty scholarly Q&A pairs grounded strictly in the passages above.
Cover varied angles: (1) doctrinal/philosophical analysis, (2) argument structure or nuance/caveat in Vivekananda's reasoning, (3) multi-paragraph synthesis within this text.

Return a JSON array of 3 objects:
[
  {{
    "bucket": "qa",
    "question": "...",
    "answer": "Detailed scholarly answer with inline [CW-...] IDs and verbatim quotes.",
    "citations": [{{"paragraph_id": "CW-...", "quote": "exact verbatim substring (>=6 words)"}}]
  }}
]"""

    if bucket == "cross_volume":
        theme = task["theme"]
        return f"""THEME: {theme}
PASSAGES FROM MULTIPLE VOLUMES:
{ctx}

Generate 2 deep cross-volume synthesis Q&A pairs that require comparing, contrasting, or tracing Vivekananda's view on "{theme}" across AT LEAST TWO DIFFERENT VOLUMES shown above.
Every answer MUST cite paragraph IDs from >= 2 different volumes and include verbatim quotes from each.

Return a JSON array of 2 objects:
[
  {{
    "bucket": "cross_volume",
    "theme": "{theme}",
    "question": "...",
    "answer": "...",
    "citations": [
      {{"paragraph_id": "CW-V...", "quote": "exact verbatim substring"}},
      {{"paragraph_id": "CW-V...", "quote": "exact verbatim substring from a DIFFERENT volume"}}
    ]
  }}
]"""

    if bucket == "concept_epistle":
        if task.get("subkind") == "sanskrit_term":
            term = task["term"]
            return f"""SANSKRIT / VEDANTA TERM: "{term}"
CANONICAL PASSAGES WHERE VIVEKANANDA USES THIS TERM:
{ctx}

Generate 2 scholarly Q&A pairs explaining how Swami Vivekananda defines, applies, or nuances the concept of "{term}" strictly based on these passages (avoiding generic textbook definitions not supported here).

Return a JSON array of 2 objects:
[
  {{
    "bucket": "concept_epistle",
    "term": "{term}",
    "question": "...",
    "answer": "...",
    "citations": [{{"paragraph_id": "CW-...", "quote": "exact verbatim substring"}}]
  }}
]"""
        else:
            d = task["doc"]
            return f"""DOCUMENT: Volume {d['volume']} — "{d['title']}" (type: {d['section_type']})
CANONICAL PASSAGES:
{ctx}

Generate 2 scholarly Q&A pairs focusing on historical/epistolary context, rhetorical intent, audience, or doctrinal nuance in this text.

Return a JSON array of 2 objects:
[
  {{
    "bucket": "concept_epistle",
    "question": "...",
    "answer": "...",
    "citations": [{{"paragraph_id": "CW-...", "quote": "exact verbatim substring"}}]
  }}
]"""

    # bucket == "fact_check"
    if not task.get("is_unverified_quote_trap"):
        q = task["tested_quote"]
        return f"""VERIFIED AUTHENTIC QUOTE TO FACT-CHECK: "{q}"
EXACT SOURCE PASSAGE:
{ctx}

Generate 1 quote-verification Q&A pair where a user asks whether Swami Vivekananda wrote/said this quote and in what context. Confirm its authenticity using the exact canonical ID and verbatim quote, plus a concise explanation of its context.

Return a JSON array with 1 object:
[
  {{
    "bucket": "fact_check",
    "is_unverified_quote_trap": false,
    "tested_quote": {json.dumps(q)},
    "question": "...",
    "answer": "...",
    "citations": [{{"paragraph_id": "CW-...", "quote": "exact verbatim substring"}}]
  }}
]"""
    else:
        trap_q = task.get("tested_quote")
        if trap_q:
            return f"""UNVERIFIED / MISATTRIBUTED QUOTE (CONFIRMED ABSENT VERBATIM FROM ALL 9 VOLUMES):
"{trap_q}"

NEARBY AUTHENTIC PASSAGES FOR OPTIONAL CONTRAST (may be empty):
{ctx if ctx else "(none)"}

Generate 1 rigorous fact-checking Q&A pair where a user asks to verify if Vivekananda said "{trap_q}".
The answer MUST explicitly state that this quote is NOT FOUND verbatim in The Complete Works of Swami Vivekananda (unverified / likely misattributed or modern paraphrase). If a nearby authentic passage above is genuinely relevant, contrast it accurately with its exact [CW-...] ID and verbatim quote; otherwise keep citations as [].

Return a JSON array with 1 object:
[
  {{
    "bucket": "fact_check",
    "is_unverified_quote_trap": true,
    "tested_quote": {json.dumps(trap_q)},
    "question": "...",
    "answer": "...",
    "citations": []
  }}
]"""
        else:
            return f"""NEARBY AUTHENTIC PASSAGE:
{ctx}

Step 1: Invent ONE realistic modern internet-style misattributed "Swami Vivekananda quote" (12-22 words) loosely inspired by the topic above, which does NOT copy phrasing verbatim from the passage (e.g., modernized corporate/self-help phrasing people wrongly attribute to him).
Step 2: Create 1 rigorous fact-checking Q&A pair where a user asks if Vivekananda said your invented misattributed quote.
The answer MUST clearly state that the quote is NOT FOUND verbatim in The Complete Works of Swami Vivekananda, and contrast it with what he actually wrote in the authentic passage above (citing its exact [CW-...] ID and a verbatim quote).

Return a JSON array with 1 object:
[
  {{
    "bucket": "fact_check",
    "is_unverified_quote_trap": true,
    "tested_quote": "your realistic misattributed quote",
    "question": "...",
    "answer": "...",
    "citations": [{{"paragraph_id": "CW-...", "quote": "exact verbatim substring from authentic passage above"}}]
  }}
]"""


def process_task(
    client,
    tracker: CostTracker,
    verifier: CorpusVerifier,
    task: dict,
    model: str,
) -> tuple[str, list[dict], list[dict]]:
    """Run generation + hard verification + 1 automatic error-guided retry for one task."""
    user_prompt = build_user_prompt(task)
    payload, _ = chat_json(
        client=client,
        tracker=tracker,
        model=model,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        temperature=0.45,
        max_tokens=4500,
        reasoning_effort="low",
    )
    items = payload if isinstance(payload, list) else payload.get("items", [payload])

    accepted: list[dict] = []
    rejected: list[dict] = []
    retry_items: list[tuple[dict, list[str]]] = []

    for item in items:
        if not isinstance(item, dict):
            continue
        item.setdefault("bucket", task["bucket"])
        if task["bucket"] == "fact_check":
            item["is_unverified_quote_trap"] = bool(task.get("is_unverified_quote_trap", False))
            if task.get("tested_quote"):
                item["tested_quote"] = task["tested_quote"]
        item["task_id"] = task["task_id"]
        item["generator_model"] = model
        audit = verifier.audit_row(item)
        if audit.passed:
            item["verifier"] = {
                "passed": True,
                "valid_citations": audit.valid_citations,
                "verified_quotes": audit.verified_quotes,
            }
            accepted.append(item)
        else:
            retry_items.append((item, audit.errors))

    # 1 automatic retry for any failed items with exact verifier error feedback
    if retry_items:
        bad_payload = [
            {"item": it, "verifier_errors": errs} for it, errs in retry_items
        ]
        repair_prompt = (
            f"{user_prompt}\n\n"
            f"The following draft item(s) FAILED exact verbatim citation verification:\n"
            f"{json.dumps(bad_payload, ensure_ascii=False)}\n\n"
            f"Fix ONLY the failed item(s) so EVERY quoted phrase matches its cited [CW-...] paragraph "
            f"CHARACTER-FOR-CHARACTER verbatim. Return a JSON array of the repaired object(s)."
        )
        try:
            repaired_payload, _ = chat_json(
                client=client,
                tracker=tracker,
                model=model,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=repair_prompt,
                temperature=0.15,
                max_tokens=3600,
                reasoning_effort="low",
            )
            repaired_list = (
                repaired_payload
                if isinstance(repaired_payload, list)
                else repaired_payload.get("items", [repaired_payload])
            )
            for item in repaired_list:
                if not isinstance(item, dict):
                    continue
                item.setdefault("bucket", task["bucket"])
                if task["bucket"] == "fact_check":
                    item["is_unverified_quote_trap"] = bool(task.get("is_unverified_quote_trap", False))
                    if task.get("tested_quote"):
                        item["tested_quote"] = task["tested_quote"]
                item["task_id"] = task["task_id"]
                item["generator_model"] = model
                item["was_repaired"] = True
                audit = verifier.audit_row(item)
                if audit.passed:
                    item["verifier"] = {
                        "passed": True,
                        "valid_citations": audit.valid_citations,
                        "verified_quotes": audit.verified_quotes,
                    }
                    accepted.append(item)
                else:
                    item["verifier_errors"] = audit.errors
                    rejected.append(item)
        except BudgetExceededError:
            raise
        except Exception:
            for it, errs in retry_items:
                it["verifier_errors"] = errs
                rejected.append(it)

    return task["task_id"], accepted, rejected


def deduplicate_rows(in_path: Path, out_path: Path, threshold: float = 0.82) -> tuple[int, int]:
    """Near-duplicate removal over questions using MinHash LSH."""
    lsh = MinHashLSH(threshold=threshold, num_perm=64)
    kept: list[dict] = []
    total = 0
    with in_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            total += 1
            row = json.loads(line)
            q_norm = normalize_for_match(row.get("question", ""))
            mh = MinHash(num_perm=64)
            for tok in q_norm.split():
                mh.update(tok.encode("utf-8"))
            if lsh.query(mh):
                continue
            lsh.insert(f"r{idx}", mh)
            row["id"] = f"VK-{len(kept)+1:06d}"
            kept.append(row)

    with out_path.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return total, len(kept)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pass 3: Multi-model verified dataset generation.")
    parser.add_argument("--primary-model", type=str, default="thinkingmachines/Inkling-2-Small")
    parser.add_argument("--secondary-model", type=str, default="nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16")
    parser.add_argument("--primary-share", type=float, default=0.70)
    parser.add_argument("--target-tasks", type=int, default=2600, help="~2.3 rows/task -> ~5,500-6,500+ rich verified rows or scale up.")
    parser.add_argument("--max-budget-usd", type=float, default=48.0)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_acc_path = OUT_DIR / "verified_raw.jsonl"
    rej_path = OUT_DIR / "rejected_candidates.jsonl"
    done_path = OUT_DIR / "done_tasks.txt"
    dedup_path = OUT_DIR / "verified_dedup.jsonl"

    docs, paras_by_doc, graph = load_resources()
    verifier = CorpusVerifier()
    tasks = build_tasks(docs, paras_by_doc, graph, verifier, target_tasks=args.target_tasks, seed=args.seed)

    done_ids: set[str] = set()
    if done_path.exists():
        done_ids = {l.strip() for l in done_path.open("r", encoding="utf-8") if l.strip()}

    todo = [t for t in tasks if t["task_id"] not in done_ids]
    print(f"Pass 3: {len(tasks)} total tasks, {len(done_ids)} completed, {len(todo)} remaining.")

    client = make_openai_client()
    tracker = CostTracker("pass3_generate", max_budget_usd=args.max_budget_usd)
    write_lock = threading.Lock()
    rng = random.Random(args.seed + 1)

    total_acc = 0
    total_rej = 0
    errors = 0

    with (
        raw_acc_path.open("a", encoding="utf-8") as f_acc,
        rej_path.open("a", encoding="utf-8") as f_rej,
        done_path.open("a", encoding="utf-8") as f_done,
    ):
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            fut_map = {}
            for t in todo:
                chosen_model = (
                    args.primary_model if rng.random() < args.primary_share else args.secondary_model
                )
                fut_map[pool.submit(process_task, client, tracker, verifier, t, chosen_model)] = t

            for fut in tqdm(as_completed(fut_map), total=len(fut_map), desc="Pass 3 Generation"):
                try:
                    tid, acc, rej = fut.result()
                    with write_lock:
                        for r in acc:
                            f_acc.write(json.dumps(r, ensure_ascii=False) + "\n")
                        for r in rej:
                            f_rej.write(json.dumps(r, ensure_ascii=False) + "\n")
                        f_done.write(tid + "\n")
                        f_acc.flush()
                        f_rej.flush()
                        f_done.flush()
                    total_acc += len(acc)
                    total_rej += len(rej)
                except BudgetExceededError as be:
                    print(f"\nBUDGET CAP HIT: {be}")
                    pool.shutdown(wait=False, cancel_futures=True)
                    break
                except Exception as exc:
                    errors += 1
                    if errors <= 10:
                        print(f"Task error: {exc}")

    raw_n, dedup_n = deduplicate_rows(raw_acc_path, dedup_path)
    # Count buckets & models in dedup output
    bucket_counts: dict[str, int] = {}
    model_counts: dict[str, int] = {}
    for line in dedup_path.open("r", encoding="utf-8"):
        r = json.loads(line)
        b = r.get("bucket", "unknown")
        m = r.get("generator_model", "unknown")
        bucket_counts[b] = bucket_counts.get(b, 0) + 1
        model_counts[m] = model_counts.get(m, 0) + 1

    summary = {
        "primary_model": args.primary_model,
        "secondary_model": args.secondary_model,
        "run_accepted": total_acc,
        "run_rejected": total_rej,
        "run_errors": errors,
        "total_verified_raw": raw_n,
        "total_verified_dedup": dedup_n,
        "bucket_counts": bucket_counts,
        "model_counts": model_counts,
        "cost": tracker.summary(),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== PASS 3 SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
