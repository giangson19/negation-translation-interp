"""FLORES-minus-4 MT benchmark: does negation degrade translation?

For each canonical item (216 all-4-lang-verified pairs) we translate the
source sentence into the requested target language(s) and score with the
four camera-ready reporting metrics:

  1. Preservation — LLM judge (Prompt A, gpt-5.6-terra). Judge labels the
     hypothesis' main-clause polarity as `affirmative` / `negated` /
     `missing` / `unclear`; preservation = fraction where judge polarity
     matches source polarity (`positive`→`affirmative`,
     `negative`→`negated`). `negation.detection.detect_negation` is kept
     as an internal QA (regex vs judge agreement) but is not the
     headline number.
  2. COMET-Kiwi — reference-free QE via `Unbabel/wmt22-cometkiwi-da`
     (src, hyp) → scalar ≈ [0, 1]; applies uniformly to pos and neg.
  3. COMET — reference-based DA via `Unbabel/wmt22-comet-da`
     (src, ref, hyp). For pos-source rows the reference is the FLORES
     parallel gold; for neg-source rows the reference is the
     GPT-generated flipped translation captured in `data/flores-minus-4/
     <lang>/eval.jsonl`.
  4. chrF — per-sentence character-n-gram F score (sacrebleu default;
     char_order=6, word_order=0, β=2) against the same `reference` as
     COMET.

Also recorded per row (not headline): `polarity_match` (regex),
`target_marker_type` (which negator the model used), and the raw
verdict/evidence from the judge for auditing.

Notes
-----
- Uses `AutoTokenizer.apply_chat_template` via `negation.modeling` — any
  chat-tuned HF model works. One model per run; loop externally.
- Scoring order at generation time: chrF written inline; COMET-Kiwi,
  COMET-DA, and the judge are all post-hoc (batched / resume-safe),
  each gated by its own `--skip_*` flag.

Usage:
    python scripts/flores_mt_benchmark.py \\
        --dataset data/flores-minus-4 \\
        --model google/gemma-3-4b-it \\
        --device cuda:0 \\
        --out outputs/flores_mt/gemma-3-4b-it.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from negation.detection import detect_negation
from negation.generation import generate_from_ids
from negation.modeling import load_model, make_chat_ids


TARGET_LANGS = ("vi", "fr", "zh")
LANGS_VERIFY = ("en", "vi", "fr", "zh")

# Reference-free QE metric. Higher = better. Range roughly 0.0–1.0.
COMET_KIWI_MODEL = "Unbabel/wmt22-cometkiwi-da"
# Reference-based DA metric. Ranks alongside COMET-Kiwi.
COMET_DA_MODEL = "Unbabel/wmt22-comet-da"
DEFAULT_QE_FLOOR = 0.65  # per-item COMET-Kiwi floor for "usable translation"

_COMET_KIWI = None
_COMET_DA = None


def _load_comet(model_id: str, cache_slot: str):
    """Lazy-load a COMET checkpoint. Uses two-slot module cache (kiwi vs da)."""
    global _COMET_KIWI, _COMET_DA
    slot = {"kiwi": _COMET_KIWI, "da": _COMET_DA}[cache_slot]
    if slot is not None:
        return slot if slot is not False else None
    try:
        from comet import download_model, load_from_checkpoint
        ckpt_path = download_model(model_id)
        m = load_from_checkpoint(ckpt_path)
    except Exception as e:
        print(f"[warn] {model_id} unavailable ({type(e).__name__}: {e}); "
              f"skipping.")
        m = False
    if cache_slot == "kiwi":
        _COMET_KIWI = m
    else:
        _COMET_DA = m
    return m if m is not False else None


def _load_comet_kiwi():
    return _load_comet(COMET_KIWI_MODEL, "kiwi")


def _load_comet_da():
    return _load_comet(COMET_DA_MODEL, "da")


def score_comet_kiwi_batch(rows: list[dict]) -> list[float | None]:
    """Reference-free QE for a batch of (src, mt) pairs. Returns [score...]
    aligned with `rows`. Prefers `source_text` (actual source in
    source_lang) when present; falls back to `source_en`. Returns all-None
    if COMET is unavailable."""
    model = _load_comet_kiwi()
    if model is None:
        return [None] * len(rows)
    data = [{"src": r.get("source_text") or r["source_en"],
             "mt": r["hypothesis"]} for r in rows]
    out = model.predict(data, batch_size=64, gpus=1, progress_bar=False)
    return [float(s) for s in out.scores]


def score_comet_da_batch(rows: list[dict]) -> list[float | None]:
    """Reference-based DA for a batch of (src, ref, mt) triples. For
    pos-source rows `ref` is FLORES gold; for neg-source rows `ref` is
    the GPT-generated flipped translation stored in
    `data/flores-minus-4/<lang>/eval.jsonl`. Rows lacking a `reference`
    are scored `None`."""
    model = _load_comet_da()
    if model is None:
        return [None] * len(rows)
    idxs, data = [], []
    for i, r in enumerate(rows):
        ref = r.get("reference") or ""
        if not ref:
            continue
        idxs.append(i)
        data.append({"src": r.get("source_text") or r["source_en"],
                     "ref": ref, "mt": r["hypothesis"]})
    scores: list[float | None] = [None] * len(rows)
    if not data:
        return scores
    out = model.predict(data, batch_size=64, gpus=1, progress_bar=False)
    for i, s in zip(idxs, out.scores):
        scores[i] = float(s)
    return scores


def _load_canonical_ids(verified_path: Path) -> set[int]:
    """Return the set of flores_ids in the canonical 216-item eval set.

    Two accepted layouts:
      - Directory (`data/flores-minus-4/`) or path to `en/eval.jsonl`:
        every flores_id present is canonical (release is pre-filtered).
      - Legacy `verified.jsonl` (top-level LLM `item_passes`): keep passes
        and intersect with the release en/eval.jsonl if available.
    """
    if verified_path.is_dir():
        p = verified_path / "en" / "eval.jsonl"
        return {int(json.loads(l)["flores_id"])
                for l in p.open() if l.strip()}
    if verified_path.name == "eval.jsonl":
        return {int(json.loads(l)["flores_id"])
                for l in verified_path.open() if l.strip()}

    ids: set[int] = set()
    with verified_path.open() as f:
        for line in f:
            d = json.loads(line)
            if bool(d.get("item_passes")):
                ids.add(int(d["flores_id"]))

    native_en = REPO_ROOT / "data/flores-minus-4/en/eval.jsonl"
    if native_en.exists():
        native_ids = {int(json.loads(l)["flores_id"])
                      for l in native_en.open() if l.strip()}
        ids &= native_ids
    return ids


def _load_main_clauses() -> dict[int, str]:
    """Load per-flores_id English main clause text from
    `data/flores-minus-4/en/eval.jsonl`'s `main_clause.text` field.
    Returns empty dict if the file is not present.
    """
    out: dict[int, str] = {}
    p = REPO_ROOT / "data/flores-minus-4/en/eval.jsonl"
    if p.exists():
        for line in p.open():
            if not line.strip():
                continue
            r = json.loads(line)
            mc = r.get("main_clause") or {}
            if isinstance(mc, dict) and mc.get("text"):
                out[int(r["flores_id"])] = mc["text"]
    return out


def filter_canonical(mt_dir: Path, verified_path: Path) -> None:
    """Filter MT baseline files to the canonical 216 all-4-lang-verified ids.

    For each ``outputs/flores_mt/*.jsonl`` that is not already a filtered
    sibling, write ``<stem>_canonical216.jsonl`` alongside it.
    """
    ids = _load_canonical_ids(verified_path)
    print(f"Canonical flores_ids: {len(ids)}")
    for src in sorted(mt_dir.glob("*.jsonl")):
        if src.name.startswith("_") or "canonical" in src.name:
            continue
        dst = src.with_name(src.stem + "_canonical216.jsonl")
        n_in = n_out = 0
        with src.open() as fi, dst.open("w") as fo:
            for line in fi:
                n_in += 1
                if int(json.loads(line)["flores_id"]) in ids:
                    fo.write(line)
                    n_out += 1
        print(f"{src.name:>32s}  {n_in:>4d} -> {n_out:>4d}  -> {dst.name}")


def _load_from_release_dir(root: Path) -> list[dict]:
    """Load per-lang `eval.jsonl` files from a released dataset dir and
    reconstruct the `{originals, flips}` schema this script expects.

    Layout: `<root>/<lang>/eval.jsonl` for lang in en/vi/fr/zh, each row
    carrying `flores_id`, `positive`, `negative`, `source_polarity`.
    """
    by_lang: dict[str, dict[int, dict]] = {}
    for lang in LANGS_VERIFY:
        p = root / lang / "eval.jsonl"
        if not p.exists():
            raise FileNotFoundError(f"expected {p}")
        by_lang[lang] = {int(json.loads(l)["flores_id"]): json.loads(l)
                         for l in p.open() if l.strip()}
    common = set.intersection(*[set(d.keys()) for d in by_lang.values()])
    rows = []
    for fid in sorted(common):
        anchor = by_lang["en"][fid]
        src_pol = anchor["source_polarity"]
        opposite = FLIP_POLARITY[src_pol]
        originals = {l: by_lang[l][fid][src_pol] for l in LANGS_VERIFY}
        flips = {l: {"flipped": by_lang[l][fid][opposite]} for l in LANGS_VERIFY}
        rows.append({
            "flores_id": fid,
            "source_polarity": src_pol,
            "src_marker_type": anchor.get("expected_marker") or None,
            "originals": originals,
            "flips": flips,
        })
    return rows


def load_dataset_rows(path: Path) -> list[dict]:
    """Load FLORES-minus-4 records.

    Accepts three inputs:
      - a directory (e.g. `data/flores-minus-4/`): loads per-lang
        `eval.jsonl` files and reconstructs `originals`/`flips` internally.
      - `flips.jsonl` (has `originals`): used as-is.
      - `verified.jsonl` (verdicts only, no text): joined to a sibling
        `flips.jsonl` in the same directory.
    """
    if path.is_dir():
        return _load_from_release_dir(path)

    rows = [json.loads(l) for l in path.open()]
    if rows and "originals" in rows[0]:
        return rows
    # Verified-only file — join to flips.jsonl in the same directory.
    flips_path = path.parent / "flips.jsonl"
    flip_by_id = {int(r["flores_id"]): r
                  for r in (json.loads(l) for l in flips_path.open())}
    joined = []
    for r in rows:
        fid = int(r["flores_id"])
        if fid in flip_by_id:
            merged = dict(flip_by_id[fid])
            merged["verdicts"] = r.get("verdicts")
            joined.append(merged)
    return joined


def compute_chrf(hypothesis: str, reference: str) -> float:
    """Per-sentence chrF (character-3gram F score, sacrebleu default)."""
    from sacrebleu.metrics import CHRF
    chrf = CHRF()
    return float(chrf.sentence_score(hypothesis, [reference]).score)


def polarity_of(text: str, lang: str) -> str:
    """Return 'negative' if a negation marker is detected, else 'positive'."""
    return "negative" if detect_negation(text, lang).detected else "positive"


FLIP_POLARITY = {"positive": "negative", "negative": "positive"}


def _iter_polarity_tasks(row: dict, polarity: str):
    """Yield (source_polarity_label, text_by_lang) per polarity to run.

    `text_by_lang` is a dict {lang: str} covering all 4 langs; caller picks
    the source-side text and the target-side reference from the same dict.

    - polarity="original": item's labeled polarity (row['originals']).
    - polarity="flipped" : opposite polarity (row['flips'][*]['flipped']),
                           labelled with the flipped source_polarity.
    - polarity="both"    : yield both.
    """
    orig_pol = row["source_polarity"]
    if polarity in ("original", "both"):
        yield (
            orig_pol,
            {l: row["originals"].get(l, "") for l in LANGS_VERIFY},
        )
    if polarity in ("flipped", "both"):
        flipped_en = row.get("flips", {}).get("en", {}).get("flipped")
        if not flipped_en:
            return
        texts = {}
        for l in LANGS_VERIFY:
            texts[l] = row.get("flips", {}).get(l, {}).get("flipped", "")
        yield (FLIP_POLARITY[orig_pol], texts)


def run(args) -> None:
    dataset_path = Path(args.dataset)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = load_dataset_rows(dataset_path)
    print(f"Loaded {len(rows)} items from {dataset_path}")
    if args.canonical_only:
        verified_path = Path(args.verified)
        canonical_ids = _load_canonical_ids(verified_path)
        rows = [r for r in rows if int(r["flores_id"]) in canonical_ids]
        print(f"  filtered to canonical-{len(rows)}")
    if args.limit > 0:
        rows = rows[: args.limit]
        print(f"  limited to {len(rows)}")

    main_clauses = _load_main_clauses()

    # Resume: skip (flores_id, source_lang, target_lang, source_polarity)
    # 4-tuples already present. Old rows without source_lang default to "en".
    done: set[tuple[int, str, str, str]] = set()
    if out_path.exists():
        with out_path.open() as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done.add((int(r["flores_id"]),
                              r.get("source_lang", "en"),
                              r["target_lang"],
                              r["source_polarity"]))
                except Exception:
                    continue
    print(f"  already done: {len(done)} (item, src, tgt, polarity) 4-tuples")

    print(f"Loading model {args.model} on {args.device} ...")
    bundle = load_model(args.model, device=args.device)
    model, tokenizer = bundle.model, bundle.tokenizer

    source_langs = tuple(args.source_langs.split(","))
    target_langs = tuple(args.target_langs.split(","))
    polarities_per_item = 2 if args.polarity == "both" else 1
    n_pairs = sum(1 for s in source_langs for t in target_langs if s != t)
    total = len(rows) * n_pairs * polarities_per_item
    n_done = 0
    t0 = time.time()

    with out_path.open("a") as fout:
        for row in rows:
            fid = int(row["flores_id"])
            for src_pol, texts in _iter_polarity_tasks(row, args.polarity):
                for src_lang in source_langs:
                    src_text = texts.get(src_lang, "")
                    if not src_text:
                        continue
                    for tgt_lang in target_langs:
                        if tgt_lang == src_lang:
                            continue
                        n_done += 1
                        if (fid, src_lang, tgt_lang, src_pol) in done:
                            continue
                        reference = texts.get(tgt_lang, "")
                        chat_ids = make_chat_ids(tokenizer, src_text, lang=tgt_lang)
                        with torch.no_grad():
                            hyp = generate_from_ids(
                                model, tokenizer, chat_ids, args.device,
                                max_new_tokens=args.max_new_tokens,
                            )
                        hyp = hyp.strip()
                        tgt_pol = polarity_of(hyp, tgt_lang)
                        tgt_marker = detect_negation(hyp, tgt_lang)
                        chrf = compute_chrf(hyp, reference) if reference else None
                        out_rec = {
                            "flores_id": fid,
                            "source_lang": src_lang,
                            "target_lang": tgt_lang,
                            "source_polarity": src_pol,
                            "src_marker_type": row.get("src_marker_type"),
                            "source_en": texts.get("en", ""),
                            "source_text": src_text,
                            "reference": reference,
                            "hypothesis": hyp,
                            "target_polarity": tgt_pol,          # regex verdict
                            "regex_polarity": tgt_pol,
                            "polarity_match": tgt_pol == src_pol,
                            "target_marker": tgt_marker.marker if tgt_marker.detected else None,
                            "target_marker_type": tgt_marker.marker_type if tgt_marker.detected else None,
                            "chrf": chrf,
                            "comet_kiwi": None,                  # filled post-hoc
                            "comet_da": None,                    # filled post-hoc
                            "judge_main_clause_polarity": None,  # filled post-hoc
                            "judge_evidence": None,
                            "model": args.model,
                        }
                        fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        if n_done % 20 == 0 or n_done == total:
                            dt = time.time() - t0
                            rate = n_done / max(dt, 1e-6)
                            eta = (total - n_done) / max(rate, 1e-6)
                            print(f"  [{n_done:>4}/{total}] "
                                  f"elapsed={dt:.1f}s  eta={eta:.1f}s", flush=True)

    print(f"\nDone → {out_path}")

    # Free GPU before loading COMET
    del model
    del bundle
    torch.cuda.empty_cache()

    if not args.skip_qe:
        score_with_qe(out_path)
    if not args.skip_comet_da:
        score_with_comet_da(out_path)
    if not args.skip_judge:
        score_with_judge(out_path, main_clauses, judge_model=args.judge_model)
    summarize(out_path, qe_floor=args.qe_floor)


def _rewrite_jsonl(out_path: Path, rows: list[dict]) -> None:
    """Atomic-ish rewrite: dump rows to <out>.tmp then rename over <out>."""
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out_path)


def score_with_qe(out_path: Path, batch_size: int = 64) -> None:
    """Add COMET-Kiwi score to every row lacking one; flushes after each batch."""
    rows = [json.loads(l) for l in out_path.open()]
    need = [i for i, r in enumerate(rows) if r.get("comet_kiwi") is None]
    if not need:
        return
    print(f"\nScoring COMET-Kiwi on {len(need)}/{len(rows)} rows ...", flush=True)
    model = _load_comet_kiwi()
    if model is None:
        return
    for chunk_start in range(0, len(need), batch_size):
        idxs = need[chunk_start:chunk_start + batch_size]
        scored = score_comet_kiwi_batch([rows[i] for i in idxs])
        for i, s in zip(idxs, scored):
            rows[i]["comet_kiwi"] = s
        _rewrite_jsonl(out_path, rows)
    print(f"  wrote QE scores to {out_path}", flush=True)
    global _COMET_KIWI
    _COMET_KIWI = None
    import gc, torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def score_with_comet_da(out_path: Path, batch_size: int = 64) -> None:
    """Add reference-based COMET-DA score to every row lacking one; flushes
    after each batch. Rows without a `reference` field are left as None."""
    rows = [json.loads(l) for l in out_path.open()]
    need = [i for i, r in enumerate(rows) if r.get("comet_da") is None]
    if not need:
        return
    print(f"\nScoring COMET-DA on {len(need)}/{len(rows)} rows ...", flush=True)
    model = _load_comet_da()
    if model is None:
        return
    for chunk_start in range(0, len(need), batch_size):
        idxs = need[chunk_start:chunk_start + batch_size]
        scored = score_comet_da_batch([rows[i] for i in idxs])
        for i, s in zip(idxs, scored):
            rows[i]["comet_da"] = s
        _rewrite_jsonl(out_path, rows)
    print(f"  wrote COMET-DA scores to {out_path}", flush=True)
    global _COMET_DA
    _COMET_DA = None
    import gc, torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def score_with_judge(out_path: Path, main_clauses: dict[int, str],
                     judge_model: str | None = None) -> None:
    """Prompt A: judge polarity preservation per (src, mt). Flushes to disk
    after every row so a crash cannot lose spent API calls.
    """
    from negation.llm_judge import judge_polarity_preservation, DEFAULT_JUDGE_MODEL
    model = judge_model or DEFAULT_JUDGE_MODEL

    rows = [json.loads(l) for l in out_path.open()]
    need = [i for i, r in enumerate(rows)
            if r.get("judge_main_clause_polarity") is None]
    if not need:
        return
    print(f"\nJudging polarity preservation (Prompt A, model={model}) "
          f"on {len(need)}/{len(rows)} rows ...", flush=True)
    t0 = time.time()
    for k, i in enumerate(need, 1):
        r = rows[i]
        fid = int(r["flores_id"])
        src_lang = r.get("source_lang", "en")
        # For en-source rows the source text and en main-clause remain valid.
        # For x-source rows we still ground the judge on the English main
        # clause (translation reference) — the judge sees the source in its
        # actual language via `source`/`source_lang`, then checks whether the
        # translation's main clause matches the source polarity.
        src_text = r.get("source_text") or r["source_en"]
        mc = main_clauses.get(fid) or r["source_en"]
        result = judge_polarity_preservation(
            source=src_text, main_clause=mc,
            source_polarity=r["source_polarity"],
            target_lang=r["target_lang"], hypothesis=r["hypothesis"],
            model=model, source_lang=src_lang,
        )
        r["judge_main_clause_polarity"] = (result.get("main_clause_polarity") or "").lower()
        r["judge_evidence"] = result.get("evidence", "")
        _rewrite_jsonl(out_path, rows)
        if k % 25 == 0 or k == len(need):
            dt = time.time() - t0
            print(f"  [{k:>4}/{len(need)}]  elapsed={dt:.1f}s", flush=True)
    print(f"  wrote judge verdicts to {out_path}", flush=True)


# Bootstrap helpers

def _bootstrap_ci(values: list[float], n_boot: int = 1000,
                  seed: int = 0) -> tuple[float, float, float]:
    """Return (mean, lo, hi) 95% percentile CI. Empty values -> (0,0,0)."""
    if not values:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return sum(values) / n, lo, hi


def _pair_by_id(rows: list[dict], key: str) -> dict[int, dict[str, float]]:
    """Return {flores_id: {pol: value}} for pos/neg pairing by item.

    `key` selects which column to pair (e.g. "comet_kiwi", "chrf").
    Only items with both polarities present AND non-null values are kept.
    """
    grouped: dict[int, dict[str, float]] = defaultdict(dict)
    for r in rows:
        v = r.get(key)
        if v is None:
            continue
        grouped[int(r["flores_id"])][r["source_polarity"]] = float(v)
    return {fid: d for fid, d in grouped.items()
            if "positive" in d and "negative" in d}


# Summary

def summarize(out_path: Path, qe_floor: float = DEFAULT_QE_FLOOR) -> None:
    """Print aggregate metrics grouped by (target_lang, source_polarity).

    Adds QE-gated polarity preservation and pos-vs-neg QE deltas with
    bootstrap CIs.
    """
    rows = [json.loads(l) for l in out_path.open()]
    print(f"\n=== Summary ({len(rows)} translations) ===")

    # per-item derived flags
    for r in rows:
        pol = (r.get("judge_main_clause_polarity") or "").lower()
        if pol in ("negated", "affirmative"):
            judge_pol = "negative" if pol == "negated" else "positive"
        else:
            judge_pol = None
        r["_judge_polarity"] = judge_pol
        r["_judge_match"] = (judge_pol == r["source_polarity"]) if judge_pol else None

    # (lang, src_pol) grouped metrics
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        grouped[(r["target_lang"], r["source_polarity"])].append(r)

    header = (f"{'lang':<4} {'src_pol':<9} {'n':>4} {'chrF':>7} "
              f"{'QE':>7} {'COMET':>7} {'reg_pm':>7} {'jdg_pm':>7} "
              f"{'jdg_pm|QE>=f':>13} {'neg_drop':>9} {'neg_hall':>9}")
    print(header)
    print("-" * len(header))
    for (lang, src_pol) in sorted(grouped.keys()):
        items = grouped[(lang, src_pol)]
        n = len(items)
        chrf_vals = [r["chrf"] for r in items if r["chrf"] is not None]
        qe_vals = [r["comet_kiwi"] for r in items if r.get("comet_kiwi") is not None]
        da_vals = [r["comet_da"] for r in items if r.get("comet_da") is not None]
        mean_chrf = sum(chrf_vals) / len(chrf_vals) if chrf_vals else 0.0
        mean_qe = sum(qe_vals) / len(qe_vals) if qe_vals else float("nan")
        mean_da = sum(da_vals) / len(da_vals) if da_vals else float("nan")

        reg_pm = sum(1 for r in items if r["polarity_match"]) / n

        jdg_items = [r for r in items if r["_judge_match"] is not None]
        jdg_pm = (sum(1 for r in jdg_items if r["_judge_match"]) / len(jdg_items)
                  if jdg_items else float("nan"))

        # Judge polarity preservation restricted to QE-passing items.
        gated = [r for r in jdg_items
                 if r.get("comet_kiwi") is not None and r["comet_kiwi"] >= qe_floor]
        jdg_pm_gated = (sum(1 for r in gated if r["_judge_match"]) / len(gated)
                        if gated else float("nan"))

        # neg_drop / neg_hall now use the JUDGE if available, else regex.
        neg_drop = neg_hall = ""
        if src_pol == "negative":
            base = jdg_items if jdg_items else items
            drop = sum(1 for r in base
                       if (r["_judge_polarity"] or r["target_polarity"]) == "positive") / max(len(base), 1)
            neg_drop = f"{drop:.3f}"
        else:
            base = jdg_items if jdg_items else items
            hall = sum(1 for r in base
                       if (r["_judge_polarity"] or r["target_polarity"]) == "negative") / max(len(base), 1)
            neg_hall = f"{hall:.3f}"

        def _fmt(x): return "  n/a" if x != x else f"{x:.3f}"  # x!=x → NaN
        print(f"{lang:<4} {src_pol:<9} {n:>4} {mean_chrf:>7.2f} "
              f"{_fmt(mean_qe):>7} {_fmt(mean_da):>7} {reg_pm:>7.3f} "
              f"{_fmt(jdg_pm):>7} {_fmt(jdg_pm_gated):>13} "
              f"{neg_drop:>9} {neg_hall:>9}")

    # paired pos-vs-neg delta per metric with bootstrap CI
    print(f"\nPaired delta (pos − neg), 95% bootstrap CI  [QE floor={qe_floor}]:")
    print(f"{'lang':<4} {'metric':<10} {'n_pairs':>7} {'mean':>7} {'ci_lo':>7} {'ci_hi':>7}")
    for lang in sorted({r["target_lang"] for r in rows}):
        sub = [r for r in rows if r["target_lang"] == lang]
        for key, label in [("comet_kiwi", "QE"),
                           ("comet_da", "COMET"),
                           ("chrf", "chrF")]:
            pairs = _pair_by_id(sub, key)
            deltas = [d["positive"] - d["negative"] for d in pairs.values()]
            mean, lo, hi = _bootstrap_ci(deltas)
            print(f"{lang:<4} {label:<10} {len(deltas):>7} "
                  f"{mean:>7.3f} {lo:>7.3f} {hi:>7.3f}")

    # regex vs judge agreement
    print("\nRegex-vs-Judge polarity agreement:")
    for lang in sorted({r["target_lang"] for r in rows}):
        base = [r for r in rows if r["target_lang"] == lang and r["_judge_polarity"] is not None]
        if not base:
            continue
        agree = sum(1 for r in base if r["regex_polarity"] == r["_judge_polarity"])
        print(f"  {lang}: {agree}/{len(base)} = {agree / len(base):.3f} agree")

    # Marker histogram on negative-source items (which VAC forms the model prefers)
    print("\nTarget-side marker types (source_polarity=negative):")
    for lang in sorted({r["target_lang"] for r in rows}):
        markers = Counter(
            r["target_marker_type"] or "<none>"
            for r in rows
            if r["target_lang"] == lang and r["source_polarity"] == "negative"
        )
        top = markers.most_common(6)
        print(f"  {lang}: " + ", ".join(f"{k}={v}" for k, v in top))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")

    # `filter_canonical` subcommand: post-hoc filter of *.jsonl outputs to
    # the canonical 216-item eval subset (all-4-lang verified AND main_clause).
    filt = sub.add_parser("filter_canonical",
                          help="Filter outputs/flores_mt/*.jsonl to the "
                               "canonical 216 all-4-lang flores_ids.")
    filt.add_argument("--mt_dir", default="outputs/flores_mt")
    filt.add_argument("--verified", default="data/flores-minus-4",
                      help="Release dir, en/eval.jsonl, or legacy verified.jsonl.")

    # default (no subcommand) == run
    ap.add_argument("--dataset", default="data/flores-minus-4",
                    help="Either a release directory (per-lang eval.jsonl) or "
                         "a legacy flips.jsonl / verified.jsonl file.")
    ap.add_argument("--model", required=False,
                    help="HF model id, e.g. google/gemma-3-4b-it")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--source_langs", default="en",
                    help="comma-separated source ISO codes. Default 'en' "
                         "(back-compat). Set to 'vi,fr,zh' with "
                         "--target_langs en for the reverse-direction "
                         "(x -> en) MT robustness run.")
    ap.add_argument("--target_langs", default="vi,fr,zh",
                    help="comma-separated ISO codes")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--canonical_only", action="store_true",
                    help="Filter input to the canonical 216 all-4-lang "
                         "flores_ids before generating.")
    ap.add_argument("--verified", default="data/flores-minus-4",
                    help="Release dir, en/eval.jsonl, or legacy verified.jsonl. "
                         "Used with --canonical_only.")
    ap.add_argument("--skip_qe", action="store_true",
                    help="Skip COMET-Kiwi scoring (reference-free QE).")
    ap.add_argument("--skip_comet_da", action="store_true",
                    help="Skip COMET-DA scoring (reference-based).")
    ap.add_argument("--skip_judge", action="store_true",
                    help="Skip LLM judge (Prompt A) for polarity preservation.")
    ap.add_argument("--judge_model", default=None,
                    help="Override judge model (default: gpt-4o-mini).")
    ap.add_argument("--qe_floor", type=float, default=DEFAULT_QE_FLOOR,
                    help="QE floor for the polarity-preservation-gated view "
                         "in the summary (per-item COMET-Kiwi >= floor).")
    ap.add_argument("--polarity", choices=["original", "flipped", "both"],
                    default="original",
                    help="Which source text to translate. 'original' keeps "
                         "existing behaviour (item's labeled polarity only). "
                         "'flipped' translates the opposite polarity text. "
                         "'both' translates both, emitting two rows per item.")
    ap.add_argument("--limit", type=int, default=0,
                    help="Debug: only process first N items")
    ap.add_argument("--out", required=False,
                    help="Output JSONL path (resume-safe)")
    ap.add_argument("--summarize_only", action="store_true",
                    help="Skip generation, just re-print summary from --out")
    args = ap.parse_args()

    if args.cmd == "filter_canonical":
        filter_canonical(Path(args.mt_dir), Path(args.verified))
        return

    if not args.out:
        ap.error("--out is required (or use `filter_canonical`)")
    if not args.summarize_only and not args.model:
        ap.error("--model is required unless --summarize_only")

    if args.summarize_only:
        if not args.skip_qe:
            score_with_qe(Path(args.out))
        if not args.skip_comet_da:
            score_with_comet_da(Path(args.out))
        if not args.skip_judge:
            main_clauses = _load_main_clauses()
            score_with_judge(Path(args.out), main_clauses,
                              judge_model=args.judge_model)
        summarize(Path(args.out), qe_floor=args.qe_floor)
    else:
        run(args)


if __name__ == "__main__":
    main()
