"""Pass 4: Stratified held-out benchmark (Vivekananda-Bench) + high-contrast DPO preference mining.

Outputs under data/passes/pass4_dpo_bench/:
  - sft_verified.jsonl       (clean SFT split, zero task_id overlap with benchmark)
  - vivekananda_bench.jsonl  (500 stratified held-out evaluation questions across all 4 buckets)
  - dpo_pairs.jsonl          (high-contrast chosen/rejected preference pairs)
  - summary.json
"""

from __future__ import annotations

import argparse
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tqdm import tqdm

from tinker_client import BudgetExceededError, CostTracker, chat_json, make_openai_client
from verifier import CorpusVerifier

ROOT = Path(__file__).resolve().parents[1]
PASS3_DIR = ROOT / "data" / "passes" / "pass3_generate"
OUT_DIR = ROOT / "data" / "passes" / "pass4_dpo_bench"

CANDIDATE_SYS = """You are a scholar of Swami Vivekananda's Complete Works. Answer the user's question clearly and precisely using ONLY the provided canonical paragraphs. Cite paragraph IDs inline as [CW-V#-###-P####] and quote verbatim. If asked about a quote that does NOT appear verbatim in the provided Complete Works passages, clearly state it is not found verbatim. Return JSON: {"answer": "...", "citations": [{"paragraph_id": "CW-...", "quote": "..."}]}."""

JUDGE_SYS = """You are a strict academic peer reviewer evaluating two answers (A and B) to a question about The Complete Works of Swami Vivekananda.
Score each answer 1-5 on:
- faithfulness: strictly grounded in the provided canonical passages without distortion or invention
- scholarly_quality: crisp, nuanced textual analysis with ZERO generic self-help/motivational clichés
- completeness: directly addresses every part of the question

Return ONLY valid JSON:
{
  "score_a": {"faithfulness": 1-5, "scholarly_quality": 1-5, "completeness": 1-5},
  "score_b": {"faithfulness": 1-5, "scholarly_quality": 1-5, "completeness": 1-5},
  "winner": "A" | "B" | "tie",
  "rationale": "1-2 sentence explanation"
}"""


def attach_context_passages(row: dict, verifier: CorpusVerifier) -> list[dict]:
    """Retrieve canonical paragraph objects referenced by this row (plus 1 nearby distractor for realism)."""
    seen: set[str] = set()
    paras: list[dict] = []
    for c in row.get("citations") or []:
        cid = str(c.get("paragraph_id", "")).strip()
        if cid and cid not in seen:
            p = verifier.get_paragraph(cid)
            if p:
                seen.add(cid)
                paras.append(p)
    # If trap row with no citations, grab 2 FTS nearest passages
    if not paras:
        q = row.get("tested_quote") or row.get("question") or ""
        toks = [t for t in q.lower().split() if t.isalpha() and len(t) >= 5][:3]
        if toks:
            try:
                rows = verifier.conn.execute(
                    "SELECT p.* FROM paragraphs_fts f JOIN paragraphs p ON p.id = f.id "
                    "WHERE paragraphs_fts MATCH ? LIMIT 2",
                    (" OR ".join(f'"{t}"' for t in toks),),
                ).fetchall()
                for r in rows:
                    d = dict(r)
                    if d["id"] not in seen:
                        seen.add(d["id"])
                        paras.append(d)
            except Exception:
                pass
    return paras


def stratified_split(rows: list[dict], bench_size: int = 500, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Split by task_id so zero prompts or sibling tasks leak between SFT and Vivekananda-Bench."""
    rng = random.Random(seed)
    by_bucket_task: dict[str, dict[str, list[dict]]] = {}
    for r in rows:
        b = r.get("bucket", "qa")
        if b == "fact_check":
            b_key = "fact_check_trap" if r.get("is_unverified_quote_trap") else "fact_check_real"
        else:
            b_key = b
        tid = r.get("task_id", r.get("id", ""))
        by_bucket_task.setdefault(b_key, {}).setdefault(tid, []).append(r)

    # Target stratified proportions for 500-question benchmark
    proportions = {
        "qa": 0.36,
        "cross_volume": 0.24,
        "concept_epistle": 0.20,
        "fact_check_real": 0.10,
        "fact_check_trap": 0.10,
    }
    bench_task_ids: set[str] = set()
    bench_rows: list[dict] = []

    actual_target = min(bench_size, max(50, int(len(rows) * 0.15)))
    for b_key, frac in proportions.items():
        need = int(round(actual_target * frac))
        tmap = by_bucket_task.get(b_key, {})
        tids = list(tmap.keys())
        rng.shuffle(tids)
        taken = 0
        for tid in tids:
            if taken >= need:
                break
            bench_task_ids.add(tid)
            # Pick 1 representative row per task for maximum benchmark diversity
            bench_rows.append(tmap[tid][0])
            taken += 1

    # Fill any shortfall from remaining tasks
    if len(bench_rows) < actual_target:
        all_tids = list({r.get("task_id", r.get("id", "")) for r in rows} - bench_task_ids)
        rng.shuffle(all_tids)
        tid_to_row = {r.get("task_id", r.get("id", "")): r for r in rows}
        for tid in all_tids:
            if len(bench_rows) >= actual_target:
                break
            bench_task_ids.add(tid)
            bench_rows.append(tid_to_row[tid])

    sft_rows = [r for r in rows if r.get("task_id", r.get("id", "")) not in bench_task_ids]
    return sft_rows, bench_rows


def mine_one_dpo_pair(
    client,
    tracker: CostTracker,
    verifier: CorpusVerifier,
    gold_row: dict,
    challenger_model: str,
    judge_model: str,
) -> dict | None:
    """Generate a challenger answer on a gold prompt, run verifier + judge, emit high-contrast DPO pair."""
    paras = attach_context_passages(gold_row, verifier)
    if not paras:
        return None
    ctx = "\n\n".join(f"[{p['id']}] (Vol. {p['volume']} | {p['title']}) {p['text']}" for p in paras)
    prompt_text = f"CANONICAL PASSAGES:\n{ctx}\n\nQUESTION:\n{gold_row['question']}"

    cand, _ = chat_json(
        client=client,
        tracker=tracker,
        model=challenger_model,
        system_prompt=CANDIDATE_SYS,
        user_prompt=prompt_text,
        temperature=0.75,
        max_tokens=2400,
        reasoning_effort="low",
    )
    if not isinstance(cand, dict) or not cand.get("answer"):
        return None

    cand_row = {
        "bucket": gold_row.get("bucket", "qa"),
        "is_unverified_quote_trap": gold_row.get("is_unverified_quote_trap", False),
        "tested_quote": gold_row.get("tested_quote"),
        "question": gold_row["question"],
        "answer": str(cand.get("answer", "")),
        "citations": cand.get("citations") or [],
    }
    cand_audit = verifier.audit_row(cand_row)

    # Case 1: Challenger failed deterministic verbatim/citation check -> instant objective hard negative!
    if not cand_audit.passed:
        return {
            "id": f"DPO-{gold_row['id']}",
            "source_row_id": gold_row["id"],
            "bucket": gold_row.get("bucket", "qa"),
            "prompt": prompt_text,
            "question": gold_row["question"],
            "chosen": gold_row["answer"],
            "rejected": cand_row["answer"],
            "chosen_model": gold_row.get("generator_model", "gold"),
            "rejected_model": challenger_model,
            "margin_type": "deterministic_verifier_failure",
            "rejected_errors": cand_audit.errors[:4],
            "context_paragraph_ids": [p["id"] for p in paras],
        }

    # Case 2: Both passed verifier -> use cross-family rubric judge to find meaningful quality gap
    judge_prompt = f"""CANONICAL PASSAGES:
{ctx}

QUESTION:
{gold_row['question']}

ANSWER A:
{gold_row['answer']}

ANSWER B:
{cand_row['answer']}"""
    j, _ = chat_json(
        client=client,
        tracker=tracker,
        model=judge_model,
        system_prompt=JUDGE_SYS,
        user_prompt=judge_prompt,
        temperature=0.1,
        max_tokens=1400,
        reasoning_effort="low",
    )
    if not isinstance(j, dict):
        return None
    sa = j.get("score_a") or {}
    sb = j.get("score_b") or {}
    tot_a = sum(float(sa.get(k, 0)) for k in ("faithfulness", "scholarly_quality", "completeness"))
    tot_b = sum(float(sb.get(k, 0)) for k in ("faithfulness", "scholarly_quality", "completeness"))
    gap = abs(tot_a - tot_b)
    if gap < 1.5:
        return None

    if tot_a > tot_b:
        chosen, rejected = gold_row["answer"], cand_row["answer"]
        cm, rm = gold_row.get("generator_model", "gold"), challenger_model
    else:
        chosen, rejected = cand_row["answer"], gold_row["answer"]
        cm, rm = challenger_model, gold_row.get("generator_model", "gold")

    return {
        "id": f"DPO-{gold_row['id']}",
        "source_row_id": gold_row["id"],
        "bucket": gold_row.get("bucket", "qa"),
        "prompt": prompt_text,
        "question": gold_row["question"],
        "chosen": chosen,
        "rejected": rejected,
        "chosen_model": cm,
        "rejected_model": rm,
        "margin_type": "rubric_judge_gap",
        "score_gap": round(gap, 2),
        "judge_rationale": j.get("rationale", ""),
        "context_paragraph_ids": [p["id"] for p in paras],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pass 4: Vivekananda-Bench split & DPO preference mining.")
    parser.add_argument("--bench-size", type=int, default=500)
    parser.add_argument("--dpo-prompts", type=int, default=1800)
    parser.add_argument("--challenger-model", type=str, default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--judge-model", type=str, default="thinkingmachines/Inkling-2-Small")
    parser.add_argument("--max-budget-usd", type=float, default=20.0)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    verifier = CorpusVerifier()

    dedup_path = PASS3_DIR / "verified_dedup.jsonl"
    rows = [json.loads(l) for l in dedup_path.open("r", encoding="utf-8") if l.strip()]
    for r in rows:
        b = str(r.get("bucket", "qa"))
        if b.startswith("concept_"):
            r["bucket"] = "concept_epistle"
        elif b not in ("qa", "cross_volume", "fact_check", "concept_epistle"):
            r["bucket"] = "qa"

    sft_rows, bench_rows = stratified_split(rows, bench_size=args.bench_size, seed=args.seed)

    # Enrich both splits with context_paragraph_ids & context_text for self-contained evaluation & SFT
    for split in (sft_rows, bench_rows):
        for r in split:
            paras = attach_context_passages(r, verifier)
            r["context_paragraph_ids"] = [p["id"] for p in paras]
            r["context_passages"] = [
                {"id": p["id"], "volume": p["volume"], "title": p["title"], "text": p["text"]}
                for p in paras
            ]

    sft_path = OUT_DIR / "sft_verified.jsonl"
    bench_path = OUT_DIR / "vivekananda_bench.jsonl"
    dpo_path = OUT_DIR / "dpo_pairs.jsonl"
    done_dpo_path = OUT_DIR / "done_dpo_ids.txt"

    with sft_path.open("w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with bench_path.open("w", encoding="utf-8") as f:
        for r in bench_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Split complete: sft_verified={len(sft_rows)}, vivekananda_bench={len(bench_rows)}")

    # Harvest free natural hard negatives from Pass 3 rejected_candidates.jsonl where matching SFT row exists
    done_ids: set[str] = set()
    if done_dpo_path.exists():
        done_ids = {l.strip() for l in done_dpo_path.open("r", encoding="utf-8") if l.strip()}

    harvested = 0
    rej_path = PASS3_DIR / "rejected_candidates.jsonl"
    sft_by_task: dict[str, dict] = {r.get("task_id", ""): r for r in sft_rows}
    if rej_path.exists() and not dpo_path.exists():
        with dpo_path.open("a", encoding="utf-8") as f_dpo, done_dpo_path.open("a", encoding="utf-8") as f_done:
            for line in rej_path.open("r", encoding="utf-8"):
                if not line.strip():
                    continue
                bad = json.loads(line)
                tid = bad.get("task_id", "")
                good = sft_by_task.get(tid)
                if not good or good["id"] in done_ids:
                    continue
                if not bad.get("answer") or bad["answer"] == good["answer"]:
                    continue
                ctx = "\n\n".join(
                    f"[{p['id']}] (Vol. {p['volume']} | {p['title']}) {p['text']}"
                    for p in good["context_passages"]
                )
                pair = {
                    "id": f"DPO-{good['id']}",
                    "source_row_id": good["id"],
                    "bucket": good.get("bucket", "qa"),
                    "prompt": f"CANONICAL PASSAGES:\n{ctx}\n\nQUESTION:\n{good['question']}",
                    "question": good["question"],
                    "chosen": good["answer"],
                    "rejected": bad["answer"],
                    "chosen_model": good.get("generator_model", "gold"),
                    "rejected_model": bad.get("generator_model", "draft"),
                    "margin_type": "pass3_repair_hard_negative",
                    "rejected_errors": bad.get("verifier_errors", [])[:4],
                    "context_paragraph_ids": good["context_paragraph_ids"],
                }
                f_dpo.write(json.dumps(pair, ensure_ascii=False) + "\n")
                f_done.write(good["id"] + "\n")
                done_ids.add(good["id"])
                harvested += 1

    print(f"Harvested {harvested} natural hard-negative DPO pairs from Pass 3.")

    rng = random.Random(args.seed + 7)
    pool_rows = [r for r in sft_rows if r["id"] not in done_ids]
    rng.shuffle(pool_rows)
    selected_for_mining = pool_rows[: args.dpo_prompts]

    client = make_openai_client()
    tracker = CostTracker("pass4_dpo", max_budget_usd=args.max_budget_usd)
    write_lock = threading.Lock()
    mined = 0
    errors = 0

    with dpo_path.open("a", encoding="utf-8") as f_dpo, done_dpo_path.open("a", encoding="utf-8") as f_done:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(
                    mine_one_dpo_pair,
                    client,
                    tracker,
                    verifier,
                    r,
                    args.challenger_model,
                    args.judge_model,
                ): r
                for r in selected_for_mining
            }
            for fut in tqdm(as_completed(futs), total=len(futs), desc="Pass 4 DPO Mining"):
                r = futs[fut]
                try:
                    pair = fut.result()
                    with write_lock:
                        if pair:
                            f_dpo.write(json.dumps(pair, ensure_ascii=False) + "\n")
                            f_dpo.flush()
                            mined += 1
                        f_done.write(r["id"] + "\n")
                        f_done.flush()
                except BudgetExceededError as be:
                    print(f"\nBUDGET CAP HIT: {be}")
                    pool.shutdown(wait=False, cancel_futures=True)
                    break
                except Exception as exc:
                    errors += 1
                    if errors <= 10:
                        print(f"DPO mining error on {r['id']}: {exc}")

    total_dpo = sum(1 for l in dpo_path.open("r", encoding="utf-8") if l.strip()) if dpo_path.exists() else 0
    summary = {
        "sft_verified_rows": len(sft_rows),
        "vivekananda_bench_rows": len(bench_rows),
        "dpo_harvested_natural": harvested,
        "dpo_mined_new": mined,
        "dpo_total_pairs": total_dpo,
        "errors": errors,
        "cost": tracker.summary(),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== PASS 4 SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
