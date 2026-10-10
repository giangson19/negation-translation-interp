"""Collect residual-stream activations from native minimal pairs.

One forward pass per sentence. Produces two outputs from the same data:
  1. directions_{lang}.pt    — mean(neg-pos) direction vectors (from extract set)
  2. residuals_{lang}_{split}.pt — per-example cached vectors (for probing)

Saves incrementally every 5 examples.

Usage:
    # All 4 languages, extract + eval
    python scripts/collect_activations.py \
        --model google/gemma-3-4b-it --device cuda:0

    # Single language, extract only (just directions, no probing cache)
    python scripts/collect_activations.py \
        --model google/gemma-3-4b-it --langs vi --splits extract --device cuda:0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from tqdm import tqdm

from negation.common import (
    load_native_pairs, make_output_dir, save_json,
    TRANSLATION_TARGETS,
)
from negation.modeling import load_model, get_decoder_layers, _get_hidden_states
from negation.positions import get_position_map


SAVE_EVERY = 5
POS_TYPES = ["final_source_token", "main_verb", "negation_token"]


def collect_one_split(
    model, tokenizer, decoder_layers, device,
    pairs, source_lang: str, target_lang: str,
    all_layers: list[int],
    residuals_path: Path,
    dtype=torch.float16,
):
    """Run forward passes, save per-example residuals to disk.

    Returns:
        residuals dict (also saved to residuals_path)
    """
    residuals = {}
    position_info = {}

    for idx, pair in enumerate(tqdm(pairs, desc=f"  [{source_lang}]", unit="pair")):
        for condition, sent in [("positive", pair.positive), ("negative", pair.negative)]:
            pair_neg = pair.negative if condition == "positive" else None
            pmap = get_position_map(
                tokenizer, sent, target_prefix="",
                lang=target_lang, source_lang=source_lang,
                pair_negative=pair_neg,
            )
            pmap["target_prefix_last"] = len(pmap["prompt_ids"]) - 1

            ids_t = torch.tensor([pmap["prompt_ids"]], device=device)
            cache = {}

            def make_hook(li):
                def hook_fn(_m, _i, out):
                    hs = _get_hidden_states(out)
                    cache[li] = hs[0].detach().cpu()
                return hook_fn

            handles = [decoder_layers[li].register_forward_hook(make_hook(li))
                       for li in all_layers]
            try:
                with torch.no_grad():
                    model(input_ids=ids_t)
            finally:
                for h in handles:
                    h.remove()

            key = f"{pair.id}_{condition}"
            residuals[key] = {}
            position_info[key] = {}

            for pt in POS_TYPES + ["target_prefix_last"]:
                pos = pmap.get(pt)
                if pos is None:
                    continue
                for li in all_layers:
                    if pos < cache[li].shape[0]:
                        residuals[key][f"layer_{li}_{pt}"] = cache[li][pos].to(dtype)
                position_info[key][pt] = int(pos)

        # Incremental save
        if (idx + 1) % SAVE_EVERY == 0:
            torch.save({"residuals": residuals}, residuals_path)

    # Final save
    torch.save({"residuals": residuals}, residuals_path)

    # Metadata
    d_model = 0
    if cache:
        d_model = int(cache[all_layers[0]].shape[-1])
    metadata = {
        "source_lang": source_lang,
        "target_lang": target_lang,
        "n_examples": len(pairs),
        "n_layers": len(all_layers),
        "d_model": d_model,
        "dtype": str(dtype),
        "pos_types": POS_TYPES + ["target_prefix_last"],
    }
    save_json(residuals_path.parent / f"{residuals_path.stem}_metadata.json", metadata)

    size_mb = residuals_path.stat().st_size / (1024 * 1024)
    print(f"    Saved {len(pairs)} pairs → {residuals_path.name} ({size_mb:.1f} MB)")
    return residuals


def compute_directions(residuals, layer_range, pos_types):
    """Compute mean(neg-pos) direction from per-example residuals.

    Args:
        residuals: dict from collect_one_split (keyed by "{id}_{condition}")
        layer_range: layers to compute directions for
        pos_types: position types to compute directions for

    Returns:
        dir_tensors: {"{layer}_{pos}": tensor}
        norms: list of dicts
    """
    # Group vectors by (condition, position, layer)
    grouped: dict = {}
    for full_key, layer_dict in residuals.items():
        condition = full_key.rsplit("_", 1)[1]  # "positive" or "negative"
        ex_id = full_key.rsplit("_", 1)[0]

        for lp_key, vec in layer_dict.items():
            parts = lp_key.split("_", 2)  # "layer", "L", "position"
            if len(parts) != 3 or parts[0] != "layer":
                continue
            li = int(parts[1])
            pt = parts[2]
            if li not in layer_range or pt not in pos_types:
                continue
            grouped.setdefault((condition, pt, li, ex_id), vec)

    # Match pos/neg by example ID
    directions = {}
    for li in layer_range:
        for pt in pos_types:
            neg_vecs, pos_vecs = [], []
            # Find all example IDs that have both conditions
            neg_ids = {k[3] for k in grouped if k[:3] == ("negative", pt, li)}
            pos_ids = {k[3] for k in grouped if k[:3] == ("positive", pt, li)}
            common = sorted(neg_ids & pos_ids)

            for eid in common:
                neg_vecs.append(grouped[("negative", pt, li, eid)].float())
                pos_vecs.append(grouped[("positive", pt, li, eid)].float())

            if not neg_vecs:
                continue

            diffs = [neg_vecs[i] - pos_vecs[i] for i in range(len(neg_vecs))]
            d = torch.stack(diffs).mean(0)
            directions[(li, pt)] = {"direction": d, "norm": float(d.norm()), "n": len(common)}

    dir_tensors = {f"{li}_{pt}": d["direction"] for (li, pt), d in directions.items()}
    norms = [
        {"layer": li, "position_type": pt, "norm": d["norm"], "n": d["n"]}
        for (li, pt), d in sorted(directions.items())
    ]
    return dir_tensors, norms


def main():
    parser = argparse.ArgumentParser(
        description="Collect activations: directions + cached residuals in one pass")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--langs", type=str, nargs="+", default=["en", "vi", "fr", "zh"])
    parser.add_argument("--splits", type=str, nargs="+", default=["extract", "eval"])
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--layer_start_frac", type=float, default=0.10,
                        help="Direction extraction: start of layer range (fraction)")
    parser.add_argument("--layer_end_frac", type=float, default=0.55,
                        help="Direction extraction: end of layer range (fraction)")
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        choices=["float16", "float32", "bfloat16"])
    parser.add_argument("--output_root", type=str, default="outputs")
    parser.add_argument("--data_root", type=str, default="data/mini-minus-4",
                        help="Dataset root: `data/mini-minus-4` (synthetic minpairs) "
                             "or `data/flores-minus-4` (naturalistic; eval-only).")
    parser.add_argument("--target_lang", type=str, default=None,
                        choices=[None, "en", "vi", "fr", "zh"],
                        help="Force this translation target for ALL --langs, "
                             "instead of the per-source default in "
                             "TRANSLATION_TARGETS. Useful for isolating "
                             "target-language effects on direction extraction.")
    args = parser.parse_args()

    model_tag = Path(args.model).name
    out_dir = make_output_dir(f"activations/{model_tag}", root=args.output_root)
    save_json(out_dir / "config.json", vars(args))
    dtype = {"float16": torch.float16,
             "float32": torch.float32,
             "bfloat16": torch.bfloat16}[args.dtype]

    print(f"\n{'='*60}")
    print(f"Collect activations: {model_tag}")
    print(f"  Languages: {args.langs}")
    print(f"  Splits: {args.splits}")
    print(f"  Output: {out_dir}")
    print(f"{'='*60}")

    # Load model once
    bundle = load_model(args.model, device=args.device)
    decoder_layers = get_decoder_layers(bundle.model)
    n_layers = len(decoder_layers)
    all_layers = list(range(n_layers))

    # Direction layer range (subset of all layers)
    lo = max(0, int(args.layer_start_frac * n_layers))
    hi = min(n_layers - 1, int(args.layer_end_frac * n_layers))
    dir_layer_range = list(range(lo, hi + 1))
    dir_pos_types = ["final_source_token", "main_verb"]

    print(f"  Total layers: {n_layers}")
    print(f"  Direction layers: {lo}-{hi}")
    print(f"  Residuals: all {n_layers} layers, {len(POS_TYPES)+1} positions")

    all_norms = {}

    for lang in args.langs:
        target_lang = args.target_lang or TRANSLATION_TARGETS[lang]
        if lang == target_lang:
            print(f"  skip {lang} (source == target)")
            continue
        print(f"\n{'-'*40}")
        print(f"  {lang.upper()} -> {target_lang.upper()}")
        print(f"{'-'*40}")

        for split in args.splits:
            pairs = load_native_pairs(lang, split, args.data_root)
            residuals_path = out_dir / f"residuals_{lang}_{split}.pt"

            print(f"\n  {split} ({len(pairs)} pairs):")
            residuals = collect_one_split(
                bundle.model, bundle.tokenizer, decoder_layers, args.device,
                pairs, lang, target_lang, all_layers,
                residuals_path, dtype=dtype,
            )

            # Compute directions from extract set only
            if split == "extract":
                dir_tensors, norms = compute_directions(
                    residuals, dir_layer_range, dir_pos_types)
                torch.save(dir_tensors, out_dir / f"directions_{lang}.pt")
                save_json(out_dir / f"direction_norms_{lang}.json", norms)
                all_norms[lang] = norms
                print(f"    {len(dir_tensors)} directions → directions_{lang}.pt")

                # Print top norms
                top = sorted(norms, key=lambda x: x["norm"], reverse=True)[:3]
                for t in top:
                    print(f"      L{t['layer']} {t['position_type']}: "
                          f"norm={t['norm']:.2f} (n={t['n']})")

    # Summary
    save_json(out_dir / "all_norms.json", all_norms)

    print(f"\n{'='*60}")
    print(f"Done.")
    print(f"  Directions: {[f'directions_{l}.pt' for l in args.langs if l in all_norms]}")
    print(f"  Residuals:  {list(out_dir.glob('residuals_*.pt'))}")
    print(f"  Output: {out_dir}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
