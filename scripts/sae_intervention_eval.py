"""SAE intervention evaluation: diff-in-means feature selection, grid over K x scope x intervention.

Intervention families:
    multiply           feats[fids] *= s        (s in [0, inf); s<1 removal, s>1 addition)
    clamp              feats[fids] = target    (target in {pos_mean, neg_mean})
    dec_vec            h += s * sum(W_dec[fids])                     (signed scale)
    dec_vec_weighted   h += s * sum(delta_f * W_dec[fids])           (signed scale)

Usage:
    # DIM K-sweep at source-region, dec_vec_weighted
    python scripts/sae_intervention_eval.py --device cuda:0 \\
        --intervention dec_vec_weighted --scales -4 4 \\
        --selection dim --layers 4 7 8 10 --k_values 10 30 100

    # K=1 single-feature hunt with a fixed feature list
    python scripts/sae_intervention_eval.py --device cuda:0 \\
        --intervention dec_vec_weighted --scales -13 13 \\
        --selection dim --layers 7 --feature_ids_json configs/k1_gemma4b_L7.json

    # Cross-lingual K=1 transfer: features from EN, applied on VI
    python scripts/sae_intervention_eval.py --device cuda:0 \\
        --intervention dec_vec_weighted --scales -13 13 \\
        --selection dim --layers 7 --feature_ids_json configs/k1_gemma4b_L7.json \\
        --feature_lang en --source_lang vi
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from tqdm import tqdm

from negation.common import (
    TRANSLATION_TARGETS, load_native_pairs, make_output_dir,
    save_csv, save_json, save_jsonl,
)
from negation.intervention_runner import (
    load_or_compute_baselines, run_intervention_cell,
)
from negation.modeling import (
    _get_hidden_states, get_decoder_layers, load_model,
)
from negation.positions import get_position_map
from negation.sae_interventions import (
    _collect_sae_acts,
    make_bridge_hook,
    make_decoder_vector_hook,
    make_sae_hook,
    select_features_dim,
)
from negation.sae_utils import load_sae


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SAE intervention evaluation (DIM only)")

    # Model / data
    p.add_argument("--model", default="google/gemma-3-4b-it")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--widths", nargs="+", default=["16k"])
    p.add_argument("--l0", default="big", choices=["small", "big"])
    p.add_argument("--data_root", default="data/mini-minus-4",
                   help="Dataset root: `data/mini-minus-4` (synthetic minpairs) "
                        "or `data/flores-minus-4` (naturalistic; eval-only).")
    p.add_argument("--discovery_data_root", default="data/mini-minus-4",
                   help="Dataset root for feature discovery on extract.jsonl; "
                        "independent of the evaluation --data_root.")
    p.add_argument("--output_root", default="outputs")
    p.add_argument("--residual_cache", type=str, default="",
                   help="Directory containing residuals_{feature_lang}_extract.pt. "
                        "If present, DIM selection encodes cached residuals in a "
                        "single SAE call. Pass '' to disable and fall back to "
                        "per-prompt forwards.")
    p.add_argument("--n_discovery", type=int, default=150)
    p.add_argument("--n_eval", type=int, default=100)
    p.add_argument("--split", type=str, default="eval",
                   choices=["extract", "eval", "test"],
                   help="Dataset split to evaluate on. Feature discovery "
                        "always uses the extract split.")
    p.add_argument("--source_lang", default="en",
                   help="Language of evaluation prompts.")
    p.add_argument("--target_lang", default=None,
                   help="Override target language (defaults to "
                        "TRANSLATION_TARGETS[source_lang]).")
    p.add_argument("--feature_lang", default=None,
                   help="Language for SAE feature discovery. Defaults to "
                        "--source_lang. Set differently for cross-lingual "
                        "transfer (e.g. --feature_lang en --source_lang vi).")

    p.add_argument("--selection", nargs="+", default=["dim"], choices=["dim"],
                   help="Only diff-in-means (DIM) selection is supported.")
    p.add_argument("--selection_position", default="final_source_token",
                   choices=["final_source_token", "main_verb"],
                   help="Position at which SAE activations are read for feature "
                        "selection (also used as anchor for scope=single_pos).")
    p.add_argument("--layers", type=int, nargs="+", required=True)
    p.add_argument("--k_values", type=int, nargs="+", default=[10, 30, 100])
    p.add_argument("--feature_ids_json", type=str, default="",
                   help="Override selection with a fixed per-layer feature set. "
                        "JSON file mapping {\"L4\": [fids...], ...}. When set, "
                        "--k_values is ignored; the sole K per layer is len(fids).")
    p.add_argument("--scopes", nargs="+", default=["source_region"],
                   choices=["single_pos", "source_region", "clause_only"],
                   help="single_pos: apply at the single --selection_position "
                        "token. clause_only: apply at per-example main-clause "
                        "token ranges from --position_ranges_json.")
    p.add_argument("--position_ranges_json", type=str, default=None,
                   help="JSON dict {example_id: [start_tok, end_tok]}. "
                        "Required when 'clause_only' is in --scopes.")

    p.add_argument("--intervention", required=True,
                   choices=["multiply", "clamp", "dec_vec", "dec_vec_weighted"])
    p.add_argument("--scales", type=float, nargs="+",
                   help="multiply: unsigned; dec_vec/dec_vec_weighted: signed")
    p.add_argument("--clamp_targets", nargs="+", default=["pos_mean", "neg_mean"],
                   choices=["pos_mean", "neg_mean"])
    p.add_argument("--clamp_capture_n", type=int, default=50,
                   help="Extract pairs used to compute clamp target means")

    p.add_argument("--random_control", action="store_true")
    p.add_argument("--bridge_control", action="store_true")

    p.add_argument("--run_tag", default="")
    return p


def validate_args(args) -> None:
    if args.intervention == "multiply":
        if not args.scales:
            raise SystemExit("--intervention multiply requires --scales (e.g. 0 2 4 6)")
        if any(s < 0 for s in args.scales):
            raise SystemExit("multiply scales must be >= 0 (use dec_vec for signed shifts)")
    elif args.intervention in ("dec_vec", "dec_vec_weighted"):
        if not args.scales:
            raise SystemExit(f"--intervention {args.intervention} requires --scales "
                             "(signed, e.g. -4 -2 2 4)")
    elif args.intervention == "clamp":
        if args.scales:
            raise SystemExit(
                "--intervention clamp does not take --scales; "
                "use --clamp_targets {pos_mean,neg_mean}")


def iter_intervention_params(args):
    if args.intervention == "multiply":
        for s in args.scales:
            yield f"s{s:g}", {"scale": float(s)}
    elif args.intervention == "clamp":
        for t in args.clamp_targets:
            yield t, {"target": t}
    elif args.intervention in ("dec_vec", "dec_vec_weighted"):
        for s in args.scales:
            yield f"s{s:+g}", {"scale": float(s)}


def infer_direction(intervention: str, param: dict) -> str:
    """Removal vs addition, derived from the parameter."""
    if intervention == "multiply":
        return "removal" if param["scale"] < 1.0 else "addition"
    if intervention == "clamp":
        return "removal" if param["target"] == "pos_mean" else "addition"
    if intervention in ("dec_vec", "dec_vec_weighted"):
        return "removal" if param["scale"] < 0 else "addition"
    raise ValueError(intervention)


def compute_clamp_targets(
    ctx, sae, layer: int, feature_ids: list[int], target: str,
    select_position: str = "final_source_token",
) -> dict[int, float]:
    """Mean activation of each feature at `select_position` on the target-polarity
    extract pairs.

    target='pos_mean' -> collect from positive sentences; 'neg_mean' -> negative.
    """
    src_polarity = "positive" if target == "pos_mean" else "negative"
    capture = {}

    def hook_fn(_m, _i, out):
        hs = _get_hidden_states(out)
        with torch.no_grad():
            capture["acts"] = sae.encode(hs[0].float())
        return out

    handle = ctx.decoder_layers[layer].register_forward_hook(hook_fn)
    accum = torch.zeros(len(feature_ids))
    n_ex = 0
    try:
        for pair in ctx.extract_pairs[:ctx.args.clamp_capture_n]:
            src_text = pair.positive if src_polarity == "positive" else pair.negative
            pair_neg = pair.negative if src_polarity == "positive" else None
            pmap = get_position_map(
                ctx.tokenizer, src_text, target_prefix="",
                lang=ctx.feature_target_lang, source_lang=ctx.feature_lang,
                pair_negative=pair_neg,
            )
            src_ids = pmap["prompt_ids"]
            pos = pmap[select_position]
            with torch.no_grad():
                ctx.model(torch.tensor([src_ids], device=ctx.device))
            for i, fid in enumerate(feature_ids):
                accum[i] += capture["acts"][pos, fid].cpu().item()
            n_ex += 1
    finally:
        handle.remove()

    return {int(fid): float(accum[i] / max(n_ex, 1)) for i, fid in enumerate(feature_ids)}


def build_hook_factory(ctx, args, sae, feature_ids, param, layer: int):
    if args.intervention == "multiply":
        s = param["scale"]
        if s == 0.0:
            def factory(positions=None):
                return make_sae_hook(sae, feature_ids, mode="zero", positions=positions)
        else:
            def factory(positions=None):
                return make_sae_hook(sae, feature_ids, mode="multiply",
                                     positions=positions, multiplier=s)
        return factory

    if args.intervention == "clamp":
        target_values = compute_clamp_targets(
            ctx, sae, layer, feature_ids, target=param["target"],
            select_position=args.selection_position)
        def factory(positions=None):
            return make_sae_hook(sae, feature_ids, mode="clamp",
                                 positions=positions, target_values=target_values)
        return factory

    if args.intervention == "dec_vec":
        s = param["scale"]
        mode = "subtract" if s < 0 else "add"
        magnitude = abs(s)
        def factory(positions=None):
            return make_decoder_vector_hook(
                sae, feature_ids, magnitude, mode, positions=positions)
        return factory

    if args.intervention == "dec_vec_weighted":
        s = param["scale"]
        mode = "subtract" if s < 0 else "add"
        magnitude = abs(s)
        neg_acts, pos_acts = _collect_sae_acts(
            sae, ctx.model, ctx.tokenizer, ctx.decoder_layers, ctx.device,
            layer, ctx.extract_pairs, ctx.feature_target_lang, ctx.feature_lang,
            select_position=args.selection_position,
            residual_cache=ctx.residual_cache,
            desc=f"weighted-delta L{layer}",
        )
        delta_full = (neg_acts.mean(0) - pos_acts.mean(0)).cpu()
        weights = delta_full[torch.tensor(feature_ids)].tolist()
        def factory(positions=None):
            return make_decoder_vector_hook(
                sae, feature_ids, magnitude, mode, positions=positions,
                weights=weights)
        return factory

    raise ValueError(args.intervention)


class Ctx:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def setup_context(args) -> Ctx:
    source_lang = args.source_lang
    target_lang = args.target_lang or TRANSLATION_TARGETS[source_lang]
    feature_lang = args.feature_lang or source_lang

    # Validate both datasets before loading a model. Fixed feature IDs still
    # need extraction pairs to compute their signed DIM weights.
    extract_pairs = load_native_pairs(
        feature_lang, "extract", args.discovery_data_root)[:args.n_discovery]
    eval_pairs = load_native_pairs(source_lang, args.split, args.data_root)[:args.n_eval]

    tag_bits = [args.intervention, f"l0_{args.l0}"]
    if args.run_tag:
        tag_bits.append(args.run_tag)
    out_dir = make_output_dir(
        f"sae_intervention_eval/{'_'.join(tag_bits)}", root=args.output_root)
    save_json(out_dir / "config.json", vars(args))

    print(f"SAE intervention eval ({args.intervention}) selection={args.selection} "
          f"sel_pos={args.selection_position} widths={args.widths} layers={args.layers} "
          f"k={args.k_values} scopes={args.scopes}")
    if args.intervention in ("multiply", "dec_vec", "dec_vec_weighted"):
        print(f"scales={args.scales}")
    else:
        print(f"clamp_targets={args.clamp_targets}")
    print(f"controls: random={args.random_control} bridge={args.bridge_control}")
    print(f"output: {out_dir}")

    bundle = load_model(args.model, device=args.device)
    model, tokenizer = bundle.model, bundle.tokenizer
    decoder_layers = get_decoder_layers(model)

    # Feature discovery uses feature_lang (extract pairs + residual cache).
    # Evaluation uses source_lang (eval pairs + prompt language).

    if feature_lang != source_lang:
        print(f"\n  CROSS-LINGUAL: features from {feature_lang} applied on {source_lang} prompts")

    # Optional residual cache fast-path for DIM selection.
    residual_cache = None
    if args.residual_cache:
        cache_file = Path(args.residual_cache) / f"residuals_{feature_lang}_extract.pt"
        if cache_file.exists():
            print(f"\n  Loading residual cache: {cache_file}")
            blob = torch.load(cache_file, map_location="cpu", weights_only=False)
            residual_cache = blob["residuals"] if isinstance(blob, dict) and "residuals" in blob else blob
            print(f"    {len(residual_cache)} prompt-entries loaded - "
                  f"DIM selection will skip model forwards")
        else:
            print(f"\n  Residual cache not found at {cache_file} - "
                  f"falling back to per-prompt forwards for selection")

    # Baselines via shared cache.
    model_slug = args.model.replace("/", "_")
    cache_path = (Path(args.output_root) / "baselines_cache" / model_slug /
                  f"baselines_{source_lang}_to_{target_lang}_n{len(eval_pairs)}.jsonl")
    baselines = load_or_compute_baselines(
        model, tokenizer, args.device,
        eval_pairs, target_lang, cache_path,
    )

    return Ctx(
        args=args, out_dir=out_dir,
        model=model, tokenizer=tokenizer, decoder_layers=decoder_layers,
        device=args.device,
        source_lang=source_lang, target_lang=target_lang,
        feature_lang=feature_lang,
        feature_target_lang=TRANSLATION_TARGETS[feature_lang],
        extract_pairs=extract_pairs, eval_pairs=eval_pairs, baselines=baselines,
        residual_cache=residual_cache,
    )


def run_selection(method: str, ctx: Ctx, sae, layer: int, top_k: int):
    if method != "dim":
        raise ValueError(f"Unsupported selection method: {method}")
    return select_features_dim(
        sae=sae, model=ctx.model, tokenizer=ctx.tokenizer,
        decoder_layers=ctx.decoder_layers, device=ctx.device,
        layer=layer, pairs=ctx.extract_pairs,
        target_lang=ctx.feature_target_lang, source_lang=ctx.feature_lang,
        top_k=top_k,
        select_position=ctx.args.selection_position,
        residual_cache=ctx.residual_cache,
    )


def make_row(width, layer, method, scope, k, intervention, param_label,
             direction, agg, selection_position: str = "final_source_token",
             extra: dict | None = None) -> dict:
    row = {
        "width": width, "layer": layer, "method": method,
        "select_pos": selection_position,
        "scope": scope,
        "k": k, "intervention": intervention, "param": param_label,
        "direction": direction,
        "flip": round(agg.get("flip_rate", 0), 1),
        "chrf": round(agg.get("mean_chrf", 0), 1),
    }
    if extra:
        row.update(extra)
    return row


def unique_k_values(k_values, n_features):
    seen = set()
    for k in k_values:
        k_eff = min(k, n_features)
        if k_eff in seen:
            continue
        seen.add(k_eff)
        yield k_eff


def _run_cell(ctx, layer, feature_ids, hook_factory, scope, direction,
              config_name, scale, position_ranges):
    """Thin wrapper over run_intervention_cell with SAE defaults."""
    return run_intervention_cell(
        model=ctx.model, tokenizer=ctx.tokenizer,
        decoder_layers=ctx.decoder_layers, device=ctx.device,
        layer=layer, pairs=ctx.eval_pairs, baselines=ctx.baselines,
        hook_factory=hook_factory,
        direction=direction,
        target_lang=ctx.target_lang, source_lang=ctx.source_lang,
        scope=scope,
        single_pos_type=ctx.args.selection_position,
        position_ranges=position_ranges,
        scale=scale,
        position_type_label=config_name,
        condition=scope,
    )


def main():
    args = build_parser().parse_args()
    validate_args(args)
    ctx = setup_context(args)

    override_fids = None
    if args.feature_ids_json:
        with open(args.feature_ids_json) as f:
            override_raw = json.load(f)
        override_fids = {int(k.lstrip("L")): [int(x) for x in v]
                         for k, v in override_raw.items()}
        print(f"\n  OVERRIDE: using fixed feature sets from {args.feature_ids_json}")
        for L in sorted(override_fids):
            print(f"    L{L}: {len(override_fids[L])} features -> {override_fids[L]}")

    position_ranges = None
    if args.position_ranges_json:
        raw = json.loads(Path(args.position_ranges_json).read_text())
        position_ranges = {k: (int(v[0]), int(v[1])) for k, v in raw.items()
                           if isinstance(v, (list, tuple)) and len(v) == 2}
        matched = sum(1 for p in ctx.eval_pairs if p.id in position_ranges)
        print(f"\n  Position ranges: loaded {len(position_ranges)}, "
              f"matched {matched}/{len(ctx.eval_pairs)} eval pairs")
    if "clause_only" in args.scopes and position_ranges is None:
        raise SystemExit("--scopes clause_only requires --position_ranges_json")

    all_summary, all_details = [], []
    top_k_selection = max(args.k_values)

    for width in args.widths:
        for layer in args.layers:
            print(f"Layer {layer}, width={width}")
            sae = load_sae(layer, ctx.device, width=width, l0=args.l0,
                           model_name=args.model)

            # Bridge control (per layer)
            if args.bridge_control:
                for scope in args.scopes:
                    def bridge_factory(positions=None):
                        return make_bridge_hook(sae, positions=positions)
                    agg, _ = _run_cell(
                        ctx, layer, feature_ids=[], hook_factory=bridge_factory,
                        scope=scope, direction="removal",
                        config_name=f"bridge_{scope}", scale=None,
                        position_ranges=position_ranges,
                    )
                    all_summary.append(make_row(
                        width, layer, "bridge", scope, 0,
                        "bridge", "n/a", "removal", agg,
                        selection_position=args.selection_position))
                    save_csv(ctx.out_dir / "summary.csv", all_summary)
                    print(f"    BRIDGE {scope}: flip={agg.get('flip_rate',0):.0f}%")

            # Selection x K x scope x intervention param
            for method in args.selection:
                print(f"\n    Selection: {method}")
                if override_fids is not None:
                    if layer not in override_fids:
                        print(f"      No override for L{layer}, skipping")
                        continue
                    feature_ids = list(override_fids[layer])
                    info = {"method": f"override_{method}",
                            "select_position": args.selection_position,
                            "feature_ids": feature_ids,
                            "n_features": len(feature_ids)}
                    k_values_used = [len(feature_ids)]
                else:
                    feature_ids, info = run_selection(method, ctx, sae, layer, top_k_selection)
                    k_values_used = args.k_values
                pos_tag = "fst" if args.selection_position == "final_source_token" else "np"
                save_json(
                    ctx.out_dir / f"selection_{method}_{pos_tag}_L{layer}_{width}.json",
                    info | {"feature_ids": feature_ids})
                if not feature_ids:
                    print(f"      No features selected, skipping")
                    continue
                print(f"      Selected {len(feature_ids)} features")

                for k in unique_k_values(k_values_used, len(feature_ids)):
                    fids_k = feature_ids[:k]
                    for scope in args.scopes:
                        for param_label, param in iter_intervention_params(args):
                            direction = infer_direction(args.intervention, param)
                            factory = build_hook_factory(ctx, args, sae, fids_k, param, layer)

                            agg, results = _run_cell(
                                ctx, layer, feature_ids=fids_k,
                                hook_factory=factory, scope=scope,
                                direction=direction,
                                config_name=f"{method}_K{k}_{scope}_{args.intervention}_{param_label}",
                                scale=param.get("scale"),
                                position_ranges=position_ranges,
                            )
                            row = make_row(width, layer, method, scope, k,
                                           args.intervention, param_label, direction, agg,
                                           selection_position=args.selection_position)
                            all_summary.append(row)
                            all_details.extend([r.to_dict() for r in results])
                            save_csv(ctx.out_dir / "summary.csv", all_summary)
                            save_jsonl(ctx.out_dir / "details.jsonl", all_details)
                            tqdm.write(
                                f"      {method} K={k} {scope} {args.intervention}={param_label} "
                                f"[{direction}]: flip={row['flip']:.0f}%")

                            # Random-K control mirrors this exact cell
                            if args.random_control:
                                n_features = sae.W_dec.shape[0]
                                rand_fids = random.sample(range(n_features), k)
                                rand_factory = build_hook_factory(
                                    ctx, args, sae, rand_fids, param, layer)
                                agg_r, results_r = _run_cell(
                                    ctx, layer, feature_ids=rand_fids,
                                    hook_factory=rand_factory, scope=scope,
                                    direction=direction,
                                    config_name=f"random_{method}_K{k}_{scope}_{args.intervention}_{param_label}",
                                    scale=param.get("scale"),
                                    position_ranges=position_ranges,
                                )
                                row_r = make_row(width, layer, f"random_{method}", scope, k,
                                                 args.intervention, param_label, direction, agg_r,
                                                 selection_position=args.selection_position)
                                all_summary.append(row_r)
                                all_details.extend([r.to_dict() for r in results_r])
                                save_csv(ctx.out_dir / "summary.csv", all_summary)
                                save_jsonl(ctx.out_dir / "details.jsonl", all_details)
                                tqdm.write(
                                    f"      RANDOM K={k} {scope} {args.intervention}={param_label} "
                                    f"[{direction}]: flip={row_r['flip']:.0f}%")


if __name__ == "__main__":
    main()
