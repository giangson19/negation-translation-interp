"""Linear probing on cached native-pair residuals (merged).

Two subcommands sharing the fit/apply primitive:

  within    -- per-lang within-language probing (train=extract, test=eval),
               plus EN->{vi,fr,zh} cross-lingual transfer, plus direction
               cosine similarity between probe weight and diff-in-means.

  pairwise  -- full N x N (train_lang, test_lang) transfer matrix at each
               (layer, position). Diagonal cells are same as `within`
               phase 1; off-diagonal reveals whether the direction is
               EN-anchored vs truly shared.

All CPU. Consumes `residuals_{lang}_{split}.pt` and (for `within`)
`directions_{lang}.pt` produced by `scripts/collect_activations.py`.

Usage
-----
    python scripts/probing.py within \\
        --residuals_dir outputs/activations/<model>/<timestamp>

    python scripts/probing.py pairwise \\
        --residuals_dir outputs/activations/<model>/<timestamp> \\
        --model_name <ModelName>
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from negation.common import make_output_dir, save_json


# shared primitives
def load_residuals(path: Path):
    return torch.load(path, map_location="cpu", weights_only=True)["residuals"]


def residuals_to_xy(residuals, layer: int, position: str):
    """Return (X, y) for the given (layer, position). y=1 negative, y=0 positive.
    Pairs are joined by example id (strip trailing _negative/_positive)."""
    key = f"layer_{layer}_{position}"
    neg_by_id, pos_by_id = {}, {}
    for full_key, layer_dict in residuals.items():
        ex_id, condition = full_key.rsplit("_", 1)
        if key not in layer_dict:
            continue
        if condition == "negative":
            neg_by_id[ex_id] = layer_dict[key].float().numpy()
        elif condition == "positive":
            pos_by_id[ex_id] = layer_dict[key].float().numpy()
    common = sorted(set(neg_by_id) & set(pos_by_id))
    if not common:
        return None, None
    neg = [neg_by_id[e] for e in common]
    pos = [pos_by_id[e] for e in common]
    X = np.stack(neg + pos)
    y = np.array([1] * len(neg) + [0] * len(pos))
    return X, y


def get_available_lp(residuals):
    layers, positions = set(), set()
    for layer_dict in residuals.values():
        for lp_key in layer_dict:
            parts = lp_key.split("_", 2)
            if len(parts) == 3 and parts[0] == "layer":
                layers.add(int(parts[1]))
                positions.add(parts[2])
    return sorted(layers), sorted(positions)


def _finite_mask(X, y):
    mask = np.isfinite(X).all(axis=1)
    if not mask.all():
        X, y = X[mask], y[mask]
    return X, y


def fit_probe(X_train, y_train):
    """Train a logistic-regression probe. Guards against inf/NaN.
    Returns fitted clf or None if too few clean rows."""
    X_train, y_train = _finite_mask(X_train, y_train)
    if len(X_train) < 10:
        return None
    clf = LogisticRegression(max_iter=5000, solver="lbfgs", C=1.0)
    clf.fit(X_train, y_train)
    return clf


def apply_probe(clf, X_test, y_test):
    """Return (test_accuracy, n_test) or (None, 0) if too few clean rows."""
    X_test, y_test = _finite_mask(X_test, y_test)
    if len(X_test) < 10:
        return None, 0
    return float(clf.score(X_test, y_test)), len(X_test)


def train_and_eval(X_train, y_train, X_test, y_test):
    """Fit + apply in one shot. Returns result dict or None."""
    X_train, y_train = _finite_mask(X_train, y_train)
    X_test, y_test = _finite_mask(X_test, y_test)
    if len(X_train) < 10 or len(X_test) < 10:
        return None
    clf = LogisticRegression(max_iter=5000, solver="lbfgs", C=1.0)
    clf.fit(X_train, y_train)
    return {
        "train_accuracy": round(float(clf.score(X_train, y_train)), 4),
        "test_accuracy":  round(float(clf.score(X_test, y_test)), 4),
        "n_train": len(X_train),
        "n_test":  len(X_test),
        "weights": clf.coef_[0],
        "clf": clf,
    }


def cosine_sim(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


# subcommand: within
def _cmd_within(args) -> None:
    res_dir = Path(args.residuals_dir)
    model_tag = res_dir.name
    out_dir = make_output_dir(f"probing/{model_tag}", root=args.output_root)
    save_json(out_dir / "config.json", vars(args))

    print(f"\n{'='*60}\nProbing v2: {model_tag}\n"
          f"  Residuals: {res_dir}\n"
          f"  Directions: {args.directions_dir or 'none (default = residuals_dir)'}\n"
          f"  Output: {out_dir}\n{'='*60}")

    directions = {}
    dir_dir = Path(args.directions_dir) if args.directions_dir else res_dir
    for lang in args.langs:
        dp = dir_dir / f"directions_{lang}.pt"
        if dp.exists():
            directions[lang] = torch.load(dp, map_location="cpu",
                                          weights_only=True)
            print(f"  Loaded directions for {lang}")

    # Phase 1: within-language (extract -> eval)
    print(f"\n{'='*60}\nPhase 1: Within-language probing\n{'='*60}")
    within_results = []
    for lang in args.langs:
        extract_path = res_dir / f"residuals_{lang}_extract.pt"
        eval_path    = res_dir / f"residuals_{lang}_eval.pt"
        if not extract_path.exists() or not eval_path.exists():
            print(f"  {lang}: missing residuals, skipping")
            continue

        extract_res = load_residuals(extract_path)
        eval_res    = load_residuals(eval_path)
        layers, positions = get_available_lp(extract_res)
        test_positions = [p for p in args.positions if p in positions]

        print(f"\n-- {lang.upper()} (extract->eval) --")
        print(f"  {'Layer':<6} {'Position':<22} {'Train':<8} {'Test':<8} {'DirCos':<8}")
        for pt in test_positions:
            for li in layers:
                X_train, y_train = residuals_to_xy(extract_res, li, pt)
                X_test,  y_test  = residuals_to_xy(eval_res,    li, pt)
                if X_train is None or X_test is None:
                    continue
                result = train_and_eval(X_train, y_train, X_test, y_test)
                if result is None:
                    continue
                weights = result.pop("weights")
                result.pop("clf")

                dir_cos = None
                dir_key = f"{li}_{pt}"
                if lang in directions and dir_key in directions[lang]:
                    d_vec = directions[lang][dir_key]
                    if isinstance(d_vec, dict):
                        d_vec = d_vec["direction"]
                    dir_cos = cosine_sim(weights, d_vec.float().numpy())

                within_results.append({
                    "lang": lang, "layer": li, "position": pt,
                    "direction_cosine": round(dir_cos, 4) if dir_cos is not None else None,
                    **result,
                })
                cos_str = f"{dir_cos:.3f}" if dir_cos is not None else "N/A"
                print(f"  L{li:<5} {pt:<22} {result['train_accuracy']:.3f}  "
                      f"{result['test_accuracy']:.3f}  {cos_str}")

    save_json(out_dir / "within_language_results.json", within_results)

    # Phase 2: EN -> others cross-lingual transfer
    print(f"\n{'='*60}\nPhase 2: Cross-lingual transfer (EN -> others)\n{'='*60}")
    transfer_results = []
    en_extract_path = res_dir / "residuals_en_extract.pt"
    if en_extract_path.exists():
        en_extract = load_residuals(en_extract_path)
        en_layers, en_positions = get_available_lp(en_extract)
        test_positions = [p for p in args.positions if p in en_positions]

        for target_lang in [l for l in args.langs if l != "en"]:
            eval_path = res_dir / f"residuals_{target_lang}_eval.pt"
            if not eval_path.exists():
                continue
            target_eval = load_residuals(eval_path)
            t_layers, t_positions = get_available_lp(target_eval)
            common_pos    = [p for p in test_positions if p in t_positions]
            common_layers = sorted(set(en_layers) & set(t_layers))

            print(f"\n-- EN -> {target_lang.upper()} --")
            print(f"  {'Layer':<6} {'Position':<22} {'Transfer':<10} "
                  f"{'EN-within':<10} {f'{target_lang.upper()}-within':<10}")
            for pt in common_pos:
                for li in common_layers:
                    X_train, y_train = residuals_to_xy(en_extract,  li, pt)
                    X_test,  y_test  = residuals_to_xy(target_eval, li, pt)
                    if X_train is None or X_test is None:
                        continue
                    clf = fit_probe(X_train, y_train)
                    if clf is None:
                        continue
                    transfer_acc, n_test = apply_probe(clf, X_test, y_test)
                    if transfer_acc is None:
                        continue

                    en_within = next(
                        (r["test_accuracy"] for r in within_results
                         if r["lang"] == "en" and r["layer"] == li
                         and r["position"] == pt), None)
                    tgt_within = next(
                        (r["test_accuracy"] for r in within_results
                         if r["lang"] == target_lang and r["layer"] == li
                         and r["position"] == pt), None)

                    transfer_results.append({
                        "train_lang": "en", "test_lang": target_lang,
                        "layer": li, "position": pt,
                        "transfer_accuracy": round(transfer_acc, 4),
                        "en_within_accuracy": en_within,
                        "target_within_accuracy": tgt_within,
                        "n_train": len(X_train), "n_test": n_test,
                    })
                    en_str  = f"{en_within:.3f}"  if en_within  else "N/A"
                    tgt_str = f"{tgt_within:.3f}" if tgt_within else "N/A"
                    print(f"  L{li:<5} {pt:<22} {transfer_acc:.3f}     "
                          f"{en_str}     {tgt_str}")

    save_json(out_dir / "cross_lingual_transfer.json", transfer_results)

    print(f"\n{'='*60}\nSummary\n{'='*60}")
    for lang in args.langs:
        lr = [r for r in within_results if r["lang"] == lang]
        if lr:
            best = max(lr, key=lambda r: r["test_accuracy"])
            extra = (f" cos={best['direction_cosine']:.3f}"
                     if best["direction_cosine"] is not None else "")
            print(f"  {lang.upper()} best: L{best['layer']} {best['position']} "
                  f"train={best['train_accuracy']:.3f} test={best['test_accuracy']:.3f}{extra}")
    for target_lang in [l for l in args.langs if l != "en"]:
        lt = [r for r in transfer_results if r["test_lang"] == target_lang]
        if lt:
            best = max(lt, key=lambda r: r["transfer_accuracy"])
            print(f"  EN->{target_lang.upper()} best transfer: "
                  f"L{best['layer']} {best['position']} acc={best['transfer_accuracy']:.3f}")

    summary = {
        "model_tag": model_tag, "langs": args.langs,
        "n_within": len(within_results), "n_transfer": len(transfer_results),
    }
    for lang in args.langs:
        lr = [r for r in within_results if r["lang"] == lang]
        if lr:
            best = max(lr, key=lambda r: r["test_accuracy"])
            summary[f"best_{lang}"] = {
                "layer": best["layer"], "position": best["position"],
                "test_accuracy": best["test_accuracy"],
            }
    save_json(out_dir / "summary.json", summary)
    print(f"\nArtifacts: {out_dir}\n{'='*60}\n")


# subcommand: pairwise
def _cmd_pairwise(args) -> None:
    res_dir = Path(args.residuals_dir)
    out_dir = make_output_dir(f"probing_pairwise/{args.model_name}",
                              root=args.output_root)
    save_json(out_dir / "config.json", vars(args))

    print(f"\n{'='*60}\nPairwise probing: {args.model_name}\n"
          f"  residuals: {res_dir}\n  output:    {out_dir}\n{'='*60}")

    residuals = {}
    for lang in args.langs:
        for split in ("extract", "eval"):
            p = res_dir / f"residuals_{lang}_{split}.pt"
            if not p.exists():
                print(f"  MISSING: {p.name}")
                continue
            print(f"  loading {p.name} ...")
            residuals[(lang, split)] = load_residuals(p)
    if not residuals:
        raise SystemExit("no residuals found")

    all_layers, all_positions = None, None
    for r in residuals.values():
        L, P = get_available_lp(r)
        all_layers = set(L) if all_layers is None else all_layers & set(L)
        all_positions = set(P) if all_positions is None else all_positions & set(P)
    layers = sorted(all_layers)
    positions = [p for p in args.positions if p in all_positions]
    print(f"  layers={len(layers)}  positions={positions}")

    results = []
    t0 = time.time()
    for train_lang in args.langs:
        if (train_lang, "extract") not in residuals:
            continue
        for test_lang in args.langs:
            if (test_lang, "eval") not in residuals:
                continue
            for pt in positions:
                for li in layers:
                    Xt, yt = residuals_to_xy(residuals[(train_lang, "extract")], li, pt)
                    Xe, ye = residuals_to_xy(residuals[(test_lang,  "eval")],    li, pt)
                    if Xt is None or Xe is None:
                        continue
                    clf = fit_probe(Xt, yt)
                    if clf is None:
                        continue
                    acc, n_test = apply_probe(clf, Xe, ye)
                    if acc is None:
                        continue
                    Xt_clean, _ = _finite_mask(Xt, yt)
                    results.append({
                        "train_lang": train_lang, "test_lang": test_lang,
                        "layer": li, "position": pt,
                        "accuracy": round(acc, 4),
                        "n_train": len(Xt_clean), "n_test": n_test,
                    })
        print(f"  {train_lang} -> *  done  ({time.time()-t0:.1f}s)")

    save_json(out_dir / "pairwise_transfer.json", results)

    peak = {}
    for train_lang in args.langs:
        for test_lang in args.langs:
            for pt in positions:
                sub = [r for r in results
                       if r["train_lang"] == train_lang
                       and r["test_lang"]  == test_lang
                       and r["position"]   == pt]
                if not sub:
                    continue
                b = max(sub, key=lambda r: r["accuracy"])
                peak[f"{train_lang}->{test_lang}|{pt}"] = {
                    "layer": b["layer"], "accuracy": b["accuracy"],
                    "n_train": b["n_train"], "n_test": b["n_test"],
                }
    save_json(out_dir / "pairwise_peak.json", peak)

    print(f"\nTotal: {len(results)} records.  Elapsed: {time.time()-t0:.1f}s")
    print(f"Artifacts: {out_dir}\n")


# entry point
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    pw = sub.add_parser("within",
                        help="Per-lang extract->eval + EN cross-transfer + direction cosine.")
    pw.add_argument("--residuals_dir", required=True)
    pw.add_argument("--directions_dir", default=None,
                    help="Defaults to residuals_dir.")
    pw.add_argument("--langs", nargs="+", default=["en", "vi", "fr", "zh"])
    pw.add_argument("--positions", nargs="+",
                    default=["final_source_token", "main_verb"])
    pw.add_argument("--output_root", default="outputs")

    pp = sub.add_parser("pairwise",
                        help="Full (train_lang, test_lang) transfer matrix.")
    pp.add_argument("--residuals_dir", required=True)
    pp.add_argument("--model_name", required=True)
    pp.add_argument("--langs", nargs="+", default=["en", "vi", "fr", "zh"])
    pp.add_argument("--positions", nargs="+",
                    default=["final_source_token", "main_verb"])
    pp.add_argument("--output_root", default="outputs")

    args = p.parse_args()
    {"within": _cmd_within, "pairwise": _cmd_pairwise}[args.cmd](args)


if __name__ == "__main__":
    main()
