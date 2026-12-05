"""Build v3.0 Verifier-Audited 8-Language Indic Dataset & Vivekananda-Bench-Indic.

Uses leak-free document partitions from v2 (`v2_train_mix.jsonl` vs `noisy_retrieval_bench.jsonl`)
and `thinkingmachines/Inkling-2-Small` (594B MoE) to produce:
  - data/passes/v3_indic/indic_sft_verified.jsonl   (~1,200 rows: 150 x 8 languages)
  - data/passes/v3_indic/benchmark_indic.jsonl      (320 rows: 40 x 8 languages)

Every row passes strict deterministic auditing:
  1. Target Indic script purity (>=35% question, >=40% answer in target Unicode script block)
  2. Zero non-existent [CW-...] IDs & zero distractor ID citations
  3. 100% verbatim English `citations[].quote` verification via `CorpusVerifier`
  4. Trap fact-checks verified absent from corpus.db with `authentic_in_complete_works == False`
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tqdm import tqdm

from tinker_client import CostTracker, extract_json_payload, make_openai_client
from verifier import CITE_ID_RE, CorpusVerifier, match_quote_in_text

ROOT = Path(__file__).resolve().parents[1]
V2_DIR = ROOT / "data" / "passes" / "v2_hard_mode"
V3_DIR = ROOT / "data" / "passes" / "v3_indic"
V3_DIR.mkdir(parents=True, exist_ok=True)

TEACHER_MODEL = "thinkingmachines/Inkling-2-Small"

INDIC_LANGUAGES: dict[str, dict[str, Any]] = {
    "hi": {"name": "Hindi", "native": "हिन्दी", "range": (0x0900, 0x097F)},
    "bn": {"name": "Bengali", "native": "বাংলা", "range": (0x0980, 0x09FF)},
    "ta": {"name": "Tamil", "native": "தமிழ்", "range": (0x0B80, 0x0BFF)},
    "te": {"name": "Telugu", "native": "తెలుగు", "range": (0x0C00, 0x0C7F)},
    "kn": {"name": "Kannada", "native": "ಕನ್ನಡ", "range": (0x0C80, 0x0CFF)},
    "ml": {"name": "Malayalam", "native": "മലയാളം", "range": (0x0D00, 0x0D7F)},
    "mr": {"name": "Marathi", "native": "मराठी", "range": (0x0900, 0x097F)},
    "gu": {"name": "Gujarati", "native": "ગુજરાતી", "range": (0x0A80, 0x0AFF)},
}


def script_ratio(text: str, lang: str) -> float:
    """Fraction of letter characters in `text` that belong to `lang`'s Indic Unicode block."""
    lo, hi = INDIC_LANGUAGES[lang]["range"]
    # Strip [CW-V#-###-P####] tags before measuring natural prose script ratio
    cleaned = CITE_ID_RE.sub("", text)
    letters = [ch for ch in cleaned if ch.isalpha()]
    if not letters:
        return 0.0
    in_script = sum(1 for ch in letters if lo <= ord(ch) <= hi)
    return in_script / len(letters)


def trim_context_passages(row: dict, max_passages: int = 8, seed: int = 42) -> tuple[list[dict], list[str], list[str]]:
    """Keep all gold passages + hard FTS5 distractors up to `max_passages`, shuffled."""
    passages = list(row.get("context_passages") or [])
    gold_ids = set(row.get("gold_paragraph_ids") or [])
    if not gold_ids:
        gold_ids = {
            str(c.get("paragraph_id", "")).strip()
            for c in (row.get("citations") or [])
            if isinstance(c, dict) and c.get("paragraph_id")
        }
    golds = [p for p in passages if p["id"] in gold_ids]
    distractors = [p for p in passages if p["id"] not in gold_ids]
    keep_d = distractors[: max(1, max_passages - len(golds))]
    combined = golds + keep_d
    rng = random.Random(f"{seed}-{row.get('id', '')}")
    rng.shuffle(combined)
    return combined, [p["id"] for p in golds], [p["id"] for p in keep_d]


def build_teacher_prompt(row: dict, lang: str) -> tuple[str, str]:
    info = INDIC_LANGUAGES[lang]
    is_fc = row.get("bucket") == "fact_check"
    is_trap = bool(row.get("is_unverified_quote_trap", False))

    if is_fc:
        sys_p = (
            f"You are a distinguished Indian literary scholar creating a verified cross-lingual dataset in {info['name']} ({info['native']}) "
            f"for The Complete Works of Swami Vivekananda.\n"
            f"Adapt the provided English fact-checking item into natural, idiomatic, dignified {info['name']} ({info['native']}).\n"
            f"RULES:\n"
            f"1. Write `question` naturally in {info['name']} (including the quoted saying rendered naturally in {info['name']}, as people share it on WhatsApp/social media).\n"
            f"2. Write `answer` naturally and scholarly in {info['name']}, faithfully preserving the exact verdict.\n"
            f"3. Do NOT translate or alter `[CW-V#-###-P####]` IDs — keep them exact inside `answer` when citing.\n"
            f"4. Do NOT put translated paraphrases inside straight double quotes \"\" in `answer`.\n"
            f"5. Set `authentic_in_complete_works` to {'false' if is_trap else 'true'}.\n"
            f'Return ONLY valid JSON: {{"question": "...", "tested_quote_indic": "...", "answer": "...", "authentic_in_complete_works": {"false" if is_trap else "true"}}}.'
        )
        usr_p = (
            f"ENGLISH QUESTION:\n{row['question']}\n\n"
            f"ENGLISH TESTED QUOTE: {row.get('tested_quote') or '(see question)'}\n"
            f"IS MISATTRIBUTION TRAP (NOT IN COMPLETE WORKS): {is_trap}\n\n"
            f"VERIFIED ENGLISH ANSWER:\n{row['answer']}"
        )
    else:
        sys_p = (
            f"You are a distinguished Indian philosophical translator & Vedanta scholar creating a verified cross-lingual dataset in {info['name']} ({info['native']}) "
            f"for The Complete Works of Swami Vivekananda.\n"
            f"Adapt the provided English scholarly Q&A into natural, literary {info['name']} ({info['native']}).\n"
            f"RULES:\n"
            f"1. Write `question` naturally in {info['name']} ({info['native']}).\n"
            f"2. Write `answer` fluently and scholarly in {info['name']} ({info['native']}), preserving traditional Vedanta/Sanskrit terms (Atman, Brahman, Maya, Karma Yoga, etc.) naturally in {info['name']} script.\n"
            f"3. Keep ALL inline `[CW-V#-###-P####]` citation tags from the English answer intact in `answer`.\n"
            f"4. Do NOT place translated paraphrases inside straight double quotes \"\" in `answer`.\n"
            f'Return ONLY valid JSON: {{"question": "...", "answer": "..."}}.'
        )
        usr_p = (
            f"ENGLISH QUESTION:\n{row['question']}\n\n"
            f"VERIFIED ENGLISH ANSWER (preserve exact [CW-...] IDs):\n{row['answer']}"
        )
    return sys_p, usr_p


def audit_indic_row(
    parsed: dict[str, Any],
    seed_row: dict[str, Any],
    lang: str,
    context_passages: list[dict],
    gold_ids: list[str],
    distractor_ids: list[str],
    verifier: CorpusVerifier,
) -> tuple[bool, dict[str, Any] | None, str]:
    q = str(parsed.get("question") or "").strip()
    a = str(parsed.get("answer") or "").strip()
    if len(q) < 12 or len(a) < 35:
        return False, None, "too_short"
    if script_ratio(q, lang) < 0.35:
        return False, None, f"low_q_script_{script_ratio(q, lang):.2f}"
    if script_ratio(a, lang) < 0.40:
        return False, None, f"low_a_script_{script_ratio(a, lang):.2f}"

    is_fc = seed_row.get("bucket") == "fact_check"
    is_trap = bool(seed_row.get("is_unverified_quote_trap", False))
    gold_set = set(gold_ids)
    dist_set = set(distractor_ids)

    # Verify canonical English citations from the verified seed row against corpus.db
    clean_cites: list[dict[str, str]] = []
    if not is_trap:
        for c in seed_row.get("citations") or []:
            if not isinstance(c, dict):
                continue
            cid = str(c.get("paragraph_id") or "").strip()
            qt = str(c.get("quote") or "").strip()
            if cid not in gold_set:
                continue
            p = verifier.get_paragraph(cid)
            if p and qt and match_quote_in_text(qt, p["text"]):
                clean_cites.append({"paragraph_id": cid, "quote": qt})
        if not clean_cites:
            return False, None, "no_verified_english_citations"

    # Check inline IDs in Indic answer
    inline_ids = set(CITE_ID_RE.findall(a))
    for cid in inline_ids:
        if not verifier.get_paragraph(cid):
            return False, None, f"invalid_inline_id_{cid}"
        if cid in dist_set:
            return False, None, f"cited_distractor_{cid}"

    if not is_trap:
        # Ensure at least one gold citation ID is referenced inline in answer
        if not (inline_ids & gold_set):
            # Append primary verified citation tag cleanly if translator dropped bracket tag
            primary_id = clean_cites[0]["paragraph_id"]
            a = f"{a} [{primary_id}]"
    else:
        # Trap row: verify original English tested_quote genuinely does not exist in corpus
        tq_en = str(seed_row.get("tested_quote") or "").strip()
        if tq_en and verifier.find_quote_anywhere(tq_en, limit=1):
            return False, None, "trap_actually_exists"
        if parsed.get("authentic_in_complete_works") is True:
            return False, None, "trap_marked_true"

    out_row: dict[str, Any] = {
        "id": f"V3-{lang.upper()}-{seed_row.get('id', seed_row.get('task_id', 'row'))}",
        "source_id": seed_row.get("id", ""),
        "lang": lang,
        "lang_name": INDIC_LANGUAGES[lang]["name"],
        "lang_native": INDIC_LANGUAGES[lang]["native"],
        "task_type": "fact_check_indic" if is_fc else "qa_indic",
        "bucket": seed_row.get("bucket", "qa"),
        "is_unverified_quote_trap": is_trap,
        "authentic_in_complete_works": (not is_trap) if is_fc else None,
        "question": q,
        "question_en": seed_row["question"],
        "tested_quote_indic": str(parsed.get("tested_quote_indic") or "").strip() if is_fc else None,
        "tested_quote_en": seed_row.get("tested_quote") if is_fc else None,
        "answer": a,
        "citations": clean_cites,
        "gold_paragraph_ids": gold_ids,
        "distractor_paragraph_ids": distractor_ids,
        "context_passages": context_passages,
        "script_ratio_q": round(script_ratio(q, lang), 3),
        "script_ratio_a": round(script_ratio(a, lang), 3),
        "generator_model": TEACHER_MODEL,
        "verified": True,
    }
    return True, out_row, "ok"


def select_tasks(
    source_rows: list[dict],
    qa_per_lang: int,
    auth_fc_per_lang: int,
    trap_fc_per_lang: int,
    seed: int,
) -> list[tuple[str, dict]]:
    rng = random.Random(seed)
    noisy = [r for r in source_rows if r.get("eval_mode", "noisy_retrieval") == "noisy_retrieval"]
    traps = [r for r in noisy if r.get("is_unverified_quote_trap")]
    auth_fc = [r for r in noisy if r.get("bucket") == "fact_check" and not r.get("is_unverified_quote_trap")]
    qas = [r for r in noisy if r.get("bucket") != "fact_check"]

    rng.shuffle(traps)
    rng.shuffle(auth_fc)
    rng.shuffle(qas)

    tasks: list[tuple[str, dict]] = []
    langs = list(INDIC_LANGUAGES.keys())
    for i, lang in enumerate(langs):
        # Stride through pools so each language gets diverse docs with minimal overlap
        qa_slice = [qas[(i * qa_per_lang + j) % len(qas)] for j in range(qa_per_lang)]
        af_slice = [auth_fc[(i * auth_fc_per_lang + j) % len(auth_fc)] for j in range(auth_fc_per_lang)]
        tr_slice = [traps[(i * trap_fc_per_lang + j) % len(traps)] for j in range(trap_fc_per_lang)]
        for r in qa_slice + af_slice + tr_slice:
            tasks.append((lang, r))
    return tasks


def generate_split(
    split_name: str,
    tasks: list[tuple[str, dict]],
    verifier: CorpusVerifier,
    tracker: CostTracker,
    workers: int,
    seed: int,
) -> tuple[list[dict], dict[str, int]]:
    client = make_openai_client()
    accepted: list[dict] = []
    reject_reasons: dict[str, int] = defaultdict(int)

    def _one(idx: int, lang: str, row: dict) -> tuple[bool, dict | None, str]:
        tracker.check_budget()
        ctx_passages, gold_ids, dist_ids = trim_context_passages(row, max_passages=8, seed=seed + idx)
        sys_p, usr_p = build_teacher_prompt(row, lang)
        for attempt in range(2):
            resp = client.chat.completions.create(
                model=TEACHER_MODEL,
                messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                temperature=0.25 if attempt == 0 else 0.1,
                max_tokens=1800,
                reasoning_effort="low",
            )
            usage = resp.usage
            pt = int(getattr(usage, "prompt_tokens", 0) or 0)
            ct = int(getattr(usage, "completion_tokens", 0) or 0)
            details = getattr(usage, "prompt_tokens_details", None)
            cached = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
            tracker.record(TEACHER_MODEL, prompt_tokens=pt, cached_tokens=cached, completion_tokens=ct)
            raw = resp.choices[0].message.content or ""
            try:
                parsed = extract_json_payload(raw)
            except Exception:
                if attempt == 0:
                    continue
                return False, None, "json_parse_error"
            ok, out_row, reason = audit_indic_row(parsed, row, lang, ctx_passages, gold_ids, dist_ids, verifier)
            if ok:
                return True, out_row, "ok"
            if attempt == 1:
                return False, None, reason
        return False, None, "failed"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_one, idx, lang, r) for idx, (lang, r) in enumerate(tasks)]
        for fut in tqdm(as_completed(futs), total=len(futs), desc=f"Gen[{split_name}]"):
            try:
                ok, out_row, reason = fut.result()
                if ok and out_row is not None:
                    accepted.append(out_row)
                else:
                    reject_reasons[reason] += 1
            except Exception as exc:
                reject_reasons[type(exc).__name__] += 1

    return accepted, dict(reject_reasons)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build v3.0 8-language Indic dataset & benchmark.")
    parser.add_argument("--train-qa-per-lang", type=int, default=114)
    parser.add_argument("--train-auth-fc-per-lang", type=int, default=18)
    parser.add_argument("--train-trap-fc-per-lang", type=int, default=18)
    parser.add_argument("--bench-qa-per-lang", type=int, default=24)
    parser.add_argument("--bench-auth-fc-per-lang", type=int, default=8)
    parser.add_argument("--bench-trap-fc-per-lang", type=int, default=8)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--max-budget-usd", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.time()
    train_src = [json.loads(l) for l in (V2_DIR / "v2_train_mix.jsonl").open(encoding="utf-8") if l.strip()]
    bench_src = [json.loads(l) for l in (V2_DIR / "noisy_retrieval_bench.jsonl").open(encoding="utf-8") if l.strip()]

    train_tasks = select_tasks(
        train_src,
        qa_per_lang=args.train_qa_per_lang,
        auth_fc_per_lang=args.train_auth_fc_per_lang,
        trap_fc_per_lang=args.train_trap_fc_per_lang,
        seed=args.seed,
    )
    bench_tasks = select_tasks(
        bench_src,
        qa_per_lang=args.bench_qa_per_lang,
        auth_fc_per_lang=args.bench_auth_fc_per_lang,
        trap_fc_per_lang=args.bench_trap_fc_per_lang,
        seed=args.seed + 999,
    )

    print(f"Generating v3.0 Indic Dataset: train_tasks={len(train_tasks)}, bench_tasks={len(bench_tasks)}")
    verifier = CorpusVerifier()
    tracker = CostTracker("v3_indic_dataset", max_budget_usd=args.max_budget_usd)

    train_rows, train_rej = generate_split("train", train_tasks, verifier, tracker, args.workers, args.seed)
    bench_rows, bench_rej = generate_split("bench", bench_tasks, verifier, tracker, args.workers, args.seed + 999)

    # Verify strict document-level zero leakage between train and bench!
    train_docs = {cid.rsplit("-P", 1)[0] for r in train_rows for cid in r["gold_paragraph_ids"]}
    bench_docs = {cid.rsplit("-P", 1)[0] for r in bench_rows for cid in r["gold_paragraph_ids"]}
    overlap = train_docs & bench_docs
    if overlap:
        print(f"Removing {len(overlap)} overlapping gold doc(s) from train split to guarantee 0% doc leakage.")
        train_rows = [
            r for r in train_rows if not ({cid.rsplit("-P", 1)[0] for cid in r["gold_paragraph_ids"]} & overlap)
        ]

    train_path = V3_DIR / "indic_sft_verified.jsonl"
    bench_path = V3_DIR / "benchmark_indic.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with bench_path.open("w", encoding="utf-8") as f:
        for r in bench_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def _by_lang(rows: list[dict]) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for code in INDIC_LANGUAGES:
            sub = [r for r in rows if r["lang"] == code]
            out[code] = {
                "total": len(sub),
                "qa": sum(1 for r in sub if r["task_type"] == "qa_indic"),
                "auth_fc": sum(1 for r in sub if r["task_type"] == "fact_check_indic" and not r["is_unverified_quote_trap"]),
                "trap_fc": sum(1 for r in sub if r["is_unverified_quote_trap"]),
            }
        return out

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "teacher_model": TEACHER_MODEL,
        "train_total": len(train_rows),
        "train_target": len(train_tasks),
        "train_pass_rate_pct": round(len(train_rows) / max(1, len(train_tasks)) * 100.0, 2),
        "train_by_lang": _by_lang(train_rows),
        "train_rejections": train_rej,
        "bench_total": len(bench_rows),
        "bench_target": len(bench_tasks),
        "bench_pass_rate_pct": round(len(bench_rows) / max(1, len(bench_tasks)) * 100.0, 2),
        "bench_by_lang": _by_lang(bench_rows),
        "bench_rejections": bench_rej,
        "doc_overlap": len(
            {cid.rsplit("-P", 1)[0] for r in train_rows for cid in r["gold_paragraph_ids"]}
            & {cid.rsplit("-P", 1)[0] for r in bench_rows for cid in r["gold_paragraph_ids"]}
        ),
        "cost": tracker.summary(),
    }
    (V3_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== v3.0 INDIC DATASET SUMMARY ===")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
