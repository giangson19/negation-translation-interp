"""Rescore an intervention_eval run with the LLM judge (Prompt B, blind).

Reads a results_{lang}.jsonl produced by scripts/intervention_eval.py, adds
Prompt B judge columns (judge_polarity_B, judge_meaning_preserved, judge_evidence) plus a derived main_flip boolean, and
rewrites `flip` (the single reported metric on the LLM path) using the judge.

Also requires the source main_clause per example_id. If the run uses a
NativePair data_root that includes a `main_clause` field (as
`data/flores-minus-4/{lang}/eval.jsonl` does), pass --data_root.
Otherwise the source sentence is used as the clause (Prompt B still works,
just less discriminating on multi-clause sources).

Writes `<stem>_llm_v4.jsonl` alongside the input, plus a `summaries_<lang>_llm_v4.json`.

Usage:
    python scripts/rescore_intervention_llm.py \\
        --results outputs/intervention_eval/add/gemma-3-4b-it_vi_srcregion_flores/<ts>/results_vi.jsonl \\
        --data_root data/flores-minus-4 --lang vi \\
        --target_lang en
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from negation.common import load_native_pairs, TRANSLATION_TARGETS
from negation.eval_criteria import (
    score_criteria2, score_criteria3, NATURALISTIC_CHRF_FLOORS,
)
from negation.llm_judge import (
    judge_intervention_flip, derive_flip,
    DEFAULT_INTERVENTION_JUDGE_MODEL, INTERVENTION_PROMPT_ID,
)


def _main_clauses_for(lang: str, data_root: str, split: str) -> dict[str, str]:
    pairs = load_native_pairs(lang, split, data_root)
    return {p.id: (p.main_clause or p.positive) for p in pairs}


def _key(r: dict) -> tuple:
    return tuple(r.get(field) for field in (
        "example_id", "layer", "scale", "position_type", "direction",
        "condition", "target_lang", "source", "baseline", "intervened",
    ))


def rescore(results_path: Path, lang: str, target_lang: str,
            data_root: str, judge_model: str, condition: str,
            split: str) -> None:
    main_clauses = _main_clauses_for(lang, data_root, split)
    rows = [json.loads(line) for line in results_path.read_text().splitlines() if line.strip()]
    for row in rows:
        row["condition"] = row.get("condition") or condition
        row["target_lang"] = target_lang
        row["direction"] = row.get("direction", "addition")
    print(f"Loaded {len(rows)} rows from {results_path}", flush=True)
    print(f"Main clauses available for {len(main_clauses)} example_ids", flush=True)

    out = results_path.with_name(results_path.stem + "_llm_v4.jsonl")

    # Auto-resume: rows from this prompt version and judge model are kept
    # as-is and skipped in this pass. Each new judgement is written +
    # flushed immediately so a crash/kill can't waste paid API calls.
    # Include layer, direction, scope and text so different cells cannot collide.

    completed: dict[tuple, dict] = {}
    if out.exists():
        for line in out.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                cr = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (cr.get("example_id")
                    and cr.get("judge_prompt_id") == INTERVENTION_PROMPT_ID
                    and cr.get("judge_model") == judge_model):
                completed[_key(cr)] = cr
        print(f"Resume: {len(completed)} rows already judged in {out.name}",
              flush=True)

    to_do = [r for r in rows if _key(r) not in completed]
    print(f"Judging {len(to_do)}/{len(rows)} rows this pass "
          f"(skipping {len(rows) - len(to_do)} already-judged)", flush=True)

    mode = "a" if out.exists() else "w"
    with out.open(mode) as fout:
        for i, r in enumerate(to_do, 1):
            direction = r.get("direction", "addition")
            source = r["source"]
            baseline = r["baseline"]
            intervened = r["intervened"]
            eid = r["example_id"]
            clause = main_clauses.get(eid) or source

            pre_polarity = "affirmative" if direction == "addition" else "negated"
            flip_j = judge_intervention_flip(
                source=source, main_clause=clause, target_lang=target_lang,
                baseline=baseline, intervened=intervened, model=judge_model,
            )
            base_pol = (flip_j.get("main_clause_polarity_A") or "").lower()
            eligible = base_pol == pre_polarity
            main_flip, flip_raw = derive_flip(flip_j, direction)
            is_refusal = r.get("is_refusal", False)

            cond = r.get("condition") or condition
            c2 = score_criteria2(intervened, target_lang)
            c3 = score_criteria3(intervened, target_lang,
                             min_words=1, min_unique_ratio=0.0, max_words=200)
            chrf = float(r.get("chrf_score", 0.0))
            c4_pass = chrf >= NATURALISTIC_CHRF_FLOORS.get(target_lang, 30.0)

            criteria1_pass = eligible and main_flip and not is_refusal
            flip = (flip_raw and eligible
                    and c2["criteria2_pass"] and c3["criteria3_pass"])

            r.update({
                "condition": cond,
                "judge_polarity_B": (flip_j.get("main_clause_polarity_B") or ""),
                "judge_meaning_preserved": (flip_j.get("meaning_preserved") or ""),
                "judge_evidence": (flip_j.get("evidence") or ""),
                "judge_model": judge_model,
                "judge_prompt_id": INTERVENTION_PROMPT_ID,
                "criteria1_eligible": eligible,
                "criteria1_pass": criteria1_pass,
                "criteria2_pass": c2["criteria2_pass"],
                "criteria3_pass": c3["criteria3_pass"],
                "criteria4_pass": c4_pass,
                "flip": flip,
                "is_refusal": is_refusal,
            })

            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            fout.flush()
            completed[_key(r)] = r

            if i % 50 == 0 or i == len(to_do):
                print(f"  [{i}/{len(to_do)}]", flush=True)

    print(f"Wrote {out} ({len(completed)} total rows)", flush=True)

    # Summaries built from the union (previously-judged + freshly-judged).
    all_rows = [completed[_key(r)] for r in rows if _key(r) in completed]

    combos: dict[tuple, list[dict]] = defaultdict(list)
    for r in all_rows:
        combos[(r.get("layer"), r.get("position_type"), r.get("scale"),
                r.get("direction"), r.get("condition"))].append(r)
    summaries = []
    for (layer, pt, scale, direction, scope), items in combos.items():
        elig = [r for r in items if r["criteria1_eligible"]]
        denom = max(len(elig), 1)
        summaries.append({
            "layer": layer, "position_type": pt, "scale": scale,
            "n_total": len(items), "n_eligible": len(elig),
            "condition": scope, "direction": direction,
            "flip_rate": round(100 * sum(r["flip"] for r in elig) / denom, 1),
        })
    summaries.sort(key=lambda r: r["flip_rate"], reverse=True)
    summ_path = results_path.parent / f"summaries_{lang}_llm_v4.json"
    summ_path.write_text(json.dumps(summaries, indent=2))
    print(f"Wrote {summ_path}")
    print("\nTop 10 combos by flip rate (LLM judge):")
    for r in summaries[:10]:
        print(f"  L{r['layer']:>2} {r['position_type']:<25s} s={r['scale']}: "
              f"flip={r['flip_rate']}% "
              f"n_elig={r['n_eligible']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, type=Path,
                    help="Path to results_{lang}.jsonl from intervention_eval.")
    ap.add_argument("--lang", required=True)
    ap.add_argument("--target_lang", default=None)
    ap.add_argument("--data_root", default="data/flores-minus-4",
                    help="Dataset root; `data/flores-minus-4` provides "
                         "per-example main_clause for Prompt B grounding.")
    ap.add_argument("--judge_model", default=DEFAULT_INTERVENTION_JUDGE_MODEL)
    ap.add_argument("--condition", default="",
                    help="Override condition tag if the original run didn't "
                         "record one. E.g. 'source_region' or 'clause_only'.")
    ap.add_argument("--split", default="eval",
                    choices=["extract", "eval", "test"],
                    help="Dataset split to load main-clause anchors from. "
                         "FLORES-minus-4 ships only `eval`; Mini-minus-4 "
                         "additionally supports `extract` and `test`.")
    args = ap.parse_args()

    target_lang = args.target_lang or TRANSLATION_TARGETS.get(args.lang, args.lang)
    rescore(args.results, args.lang, target_lang, args.data_root,
            args.judge_model, args.condition, args.split)


if __name__ == "__main__":
    main()
