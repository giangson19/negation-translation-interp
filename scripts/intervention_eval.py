"""Unified intervention evaluation for decoder-only models with 4-criteria scoring.

Selects the intervention primitive via ``--mode``:

    add            h' = h + s * d          (addition: pos→neg polarity flip)
    subtract       h' = h - s * d          (removal: neg→pos polarity flip)

Cross-source transfer is expressed by pointing ``--directions`` at a directions
file extracted from a *different* language than ``--lang``. Use ``--dir_lang``
to tag the output dir accordingly.

Position scope defaults to single-position at the direction's own extraction
label (``--positions``, e.g. main_verb). Use ``--source_region`` to broaden
to the source span, or ``--position_ranges_json`` for per-example clauses.

Output layout:

    outputs/intervention_eval/<mode>/<model_slug>_<src>[_dir=<dir_lang>]_<pos_tag>/<ts>/

Shared baseline cache at
``outputs/baselines_cache/{model_slug}/baselines_{src}_to_{tgt}_n{N}.jsonl``.

Usage:
    # Addition (canonical DIM protocol, mv, single-position)
    python scripts/intervention_eval.py \\
        --mode add \\
        --model google/gemma-3-4b-it \\
        --directions outputs/activations/gemma-3-4b-it/<ts>/directions_en.pt \\
        --lang en --layers 10 --positions main_verb --scales 4.0 \\
        --device cuda:0

    # Subtraction, source-region scope
    python scripts/intervention_eval.py \\
        --mode subtract \\
        --model google/gemma-3-4b-it \\
        --directions outputs/activations/gemma-3-4b-it/<ts>/directions_en.pt \\
        --lang en --layers 10 --positions main_verb --scales 4.0 \\
        --source_region --device cuda:0

    # Cross-source subtraction (EN direction, FR eval)
    python scripts/intervention_eval.py \\
        --mode subtract \\
        --model google/gemma-3-4b-it \\
        --directions outputs/activations/gemma-3-4b-it/<ts>/directions_en.pt \\
        --dir_lang en --lang fr --layers 10 --positions main_verb --scales 4.0 \\
        --source_region --device cuda:0

    # Config-driven multi-lang sweep (FLORES-minus-4 canonical peaks). Loads
    # model ONCE and sweeps langs in-process; overrides --model/--directions/
    # --lang/--layers/--positions/--scales with per-lang values from the yaml.
    python scripts/intervention_eval.py \\
        --mode add --config configs/flores_peaks.yaml \\
        --model_key Qwen3.5-9B --device cuda:0 \\
        --data_root data/flores-minus-4 --output_tag flores --n 500 \\
        --source_region
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from tqdm import tqdm

from negation.common import (
    NativePair, load_native_pairs, make_output_dir, save_json, save_jsonl,
    TRANSLATION_TARGETS,
)
from negation.modeling import load_model, get_decoder_layers, make_chat_ids
from negation.hooks import make_direction_hook
from negation.generation import generate_from_ids
from negation.intervention_runner import (
    Baselines, PositionUnresolvable, load_or_compute_baselines,
    resolve_positions,
)
from negation.eval_criteria import (
    score_example, score_example_llm, aggregate_results, CriteriaResult,
)


SAVE_EVERY = 5
REMOVAL_MODES = {"subtract"}
ADDITION_MODES = {"add"}
ALL_MODES = ADDITION_MODES | REMOVAL_MODES


def _load_directions(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def _get_d_vec(directions: dict, layer: int, pos_type: str) -> torch.Tensor | None:
    key = f"{layer}_{pos_type}"
    if key not in directions:
        return None
    d = directions[key]
    if isinstance(d, dict):
        d = d["direction"]
    return d.float()


def _resolve_scope(source_region: bool, position_ranges_json: str | None) -> str:
    """Map dense CLI flags to the unified Scope literal."""
    if position_ranges_json:
        return "clause_only"
    if source_region:
        return "source_region"
    return "single_pos"


def run_eval(
    bundle, decoder_layers, pairs: list[NativePair],
    directions: dict, mode: str, lang: str, target_lang: str,
    layers: list[int], scales: list[float], pos_types: list[str],
    out_dir: Path, device: str,
    source_region: bool,
    baselines: dict[str, Baselines],
    position_ranges: dict[str, tuple[int, int]] | None = None,
    use_llm_judge: bool = False,
    judge_model: str | None = None,
    condition: str = "",
):
    """Run intervention evaluation across (layer, pos, scale) combos.

    For addition the input sentence is pair.positive and success is
    negation appearing. For removal the input is pair.negative and
    success is negation disappearing.
    """
    model, tokenizer = bundle.model, bundle.tokenizer
    addition_mode = mode in ADDITION_MODES
    score_direction = "addition" if addition_mode else "removal"
    use_positive = addition_mode

    scope = _resolve_scope(source_region,
                           None if position_ranges is None else "ranges")

    # Build test configs
    test_configs = []
    for layer in layers:
        for pt in pos_types:
            key = f"{layer}_{pt}"
            if key not in directions:
                continue
            for scale in scales:
                test_configs.append((layer, pt, scale, key))

    print(f"\n  Testing {len(test_configs)} combos x {len(pairs)} examples "
          f"[mode={mode}, direction={score_direction}]")

    all_results: list[dict] = []
    summaries: list[dict] = []
    ckpt_results = out_dir / f"results_{lang}.jsonl"

    for layer, pos_type, scale, _ in tqdm(test_configs, desc="Combos", unit="combo"):
        d_vec = _get_d_vec(directions, layer, pos_type)
        if d_vec is None:
            continue

        combo_results: list[CriteriaResult] = []

        for pair in pairs:
            bl = baselines[pair.id]
            sent = pair.positive if use_positive else pair.negative
            pair_negative_for_pmap = pair.negative if use_positive else None

            try:
                target_positions = resolve_positions(
                    pair, sent, tokenizer, target_lang, lang, scope,
                    single_pos_type=pos_type,
                    position_ranges=position_ranges,
                    pair_negative=pair_negative_for_pmap,
                )
            except PositionUnresolvable:
                continue

            hook = make_direction_hook(
                d_vec, mode=mode, scale=scale, device=device,
                positions=target_positions,
            )

            h = decoder_layers[layer].register_forward_hook(hook)
            chat_ids = make_chat_ids(tokenizer, sent, lang=target_lang)
            intervened = generate_from_ids(model, tokenizer, chat_ids, device)
            h.remove()

            if use_positive:
                baseline = bl.pos
                opposite = bl.neg
            else:
                baseline = bl.neg
                opposite = bl.pos

            if use_llm_judge:
                result = score_example_llm(
                    example_id=pair.id,
                    direction=score_direction,
                    source=sent,
                    main_clause=getattr(pair, "main_clause", "") or sent,
                    baseline=baseline,
                    intervened=intervened,
                    opposite_baseline=opposite,
                    target_lang=target_lang,
                    layer=layer,
                    scale=scale,
                    position_type=pos_type,
                    condition=condition,
                    judge_model=judge_model,
                )
            else:
                result = score_example(
                    example_id=pair.id,
                    direction=score_direction,
                    source=sent,
                    baseline=baseline,
                    intervened=intervened,
                    opposite_baseline=opposite,
                    target_lang=target_lang,
                    layer=layer,
                    scale=scale,
                    position_type=pos_type,
                    condition=condition,
                )
            combo_results.append(result)
            all_results.append(result.to_dict())

        if len(all_results) % (SAVE_EVERY * len(pairs)) < len(pairs):
            save_jsonl(ckpt_results, all_results)

        agg = aggregate_results(combo_results)
        agg.update({"layer": layer, "position_type": pos_type, "scale": scale,
                    "mode": mode})
        summaries.append(agg)

        tqdm.write(
            f"  [{mode}] L{layer:2d} {pos_type:25s} s={scale}: "
            f"flip={agg.get('flip_rate', 0):.0f}% "
            f"({agg.get('criteria1_pass', 0)}/{agg.get('n_eligible', 0)} eligible) "
            f"chrF={agg.get('mean_chrf', 0):.1f}"
        )

    save_jsonl(ckpt_results, all_results)
    save_json(out_dir / f"summaries_{lang}.json", summaries)
    return summaries, all_results


def _pos_tag(source_region: bool) -> str:
    return "srcregion" if source_region else "singlepos"


def _condition_tag(source_region: bool, position_ranges_json: str | None) -> str:
    """Semantic label for the intervention scope (drives flip composition)."""
    if position_ranges_json:
        return "clause_only"
    if source_region:
        return "source_region"
    return "single_pos"


def _run_lang(args, bundle, decoder_layers, *,
              lang: str, hf_id: str, directions_path: Path,
              layers: list[int] | None, scales: list[float],
              pos_types: list[str]) -> None:
    """Single (mode, lang, peak) run using an already-loaded model.

    `layers=None` means "all layers in the directions file".
    """
    model_tag = Path(hf_id).name
    dir_lang = args.dir_lang or lang
    target_lang = args.target_lang or TRANSLATION_TARGETS[lang]
    pos_tag = _pos_tag(args.source_region)

    # outputs/intervention_eval/<mode>/<model_slug>_<src>[_dir=X]_<pos_tag>/<ts>/
    subdir_parts = [model_tag, lang]
    if dir_lang != lang:
        subdir_parts.append(f"dir={dir_lang}")
    subdir_parts.append(pos_tag)
    if args.output_tag:
        subdir_parts.append(args.output_tag)
    out_dir = make_output_dir(
        f"intervention_eval/{args.mode}/{'_'.join(subdir_parts)}",
        root=args.output_root)
    save_json(out_dir / "config.json", {
        **vars(args),
        "resolved_lang": lang,
        "resolved_model": hf_id,
        "resolved_directions": str(directions_path),
        "resolved_layers": layers,
        "resolved_scales": scales,
        "resolved_positions": pos_types,
    })

    print(f"\n{'=' * 60}")
    print(f"Intervention eval: mode={args.mode}  {model_tag}  "
          f"({lang}→{target_lang}, dir={dir_lang}, pos={pos_tag})")
    print(f"Output: {out_dir}")
    print(f"{'=' * 60}")

    directions = _load_directions(directions_path)
    available_layers = sorted(set(int(k.split("_")[0]) for k in directions.keys()))
    available_positions = sorted(set("_".join(k.split("_")[1:])
                                     for k in directions.keys()))
    if layers is not None:
        available_layers = [l for l in available_layers if l in layers]
    test_positions = [p for p in pos_types if p in available_positions]

    print(f"Layers: {available_layers}")
    print(f"Positions: {test_positions}")
    print(f"Scales: {scales}")

    pairs = load_native_pairs(lang, args.split, args.data_root)[:args.n]
    print(f"Eval examples: {len(pairs)}")

    model_slug = hf_id.replace("/", "_")
    cache_path = (Path(args.output_root) / "baselines_cache" / model_slug /
                  f"baselines_{lang}_to_{target_lang}_n{len(pairs)}.jsonl")
    baselines = load_or_compute_baselines(
        bundle.model, bundle.tokenizer, args.device,
        pairs, target_lang, cache_path,
    )

    position_ranges: dict[str, tuple[int, int]] | None = None
    if args.position_ranges_json:
        raw = json.loads(Path(args.position_ranges_json).read_text())
        position_ranges = {k: (int(v[0]), int(v[1])) for k, v in raw.items()
                           if not k.startswith("_") and isinstance(v, list)}
        matched = sum(1 for p in pairs if p.id in position_ranges)
        print(f"Position ranges: loaded {len(position_ranges)}, matched {matched}/{len(pairs)} pairs")

    condition = _condition_tag(args.source_region, args.position_ranges_json)

    summaries, _ = run_eval(
        bundle, decoder_layers, pairs, directions,
        mode=args.mode, lang=lang, target_lang=target_lang,
        layers=available_layers, scales=scales, pos_types=test_positions,
        out_dir=out_dir, device=args.device,
        source_region=args.source_region,
        baselines=baselines,
        position_ranges=position_ranges,
        use_llm_judge=args.use_llm_judge,
        judge_model=args.judge_model,
        condition=condition,
    )

    print(f"\n{'=' * 60}")
    print(f"RESULTS: {lang} mode={args.mode} ({model_tag})")
    print(f"{'=' * 60}")

    ranked = sorted(summaries, key=lambda r: r.get("flip_rate", 0),
                    reverse=True)
    print(f"\nTop 10 by flip rate:")
    for r in ranked[:10]:
        print(f"  L{r['layer']:2d} {r['position_type']:25s} s={r['scale']}: "
              f"flip={r['flip_rate']:.0f}% "
              f"c2={r['criteria2_rate']:.0f}% c3={r['criteria3_rate']:.0f}% "
              f"c4={r['criteria4_rate']:.0f}% chrF={r['mean_chrf']:.1f}")

    save_json(out_dir / f"summary_{lang}.json", {
        "mode": args.mode, "model": hf_id, "lang": lang,
        "dir_lang": dir_lang, "target_lang": target_lang,
        "pos_scope": pos_tag, "n_eval": len(pairs),
        "n_combos": len(summaries), "top": ranked[:5],
    })

    print(f"\nArtifacts: {out_dir}")
    print(f"{'=' * 60}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Unified direction-based intervention evaluation")
    parser.add_argument("--mode", type=str, default="add", choices=sorted(ALL_MODES),
                        help="Intervention primitive. See module docstring.")
    # Config-driven mode (multi-lang sweep with pinned peaks)
    parser.add_argument("--config", type=str, default=None,
                        help="YAML with per-(model,lang) peaks. When set, "
                             "--model_key selects the model entry and --langs "
                             "picks the langs to sweep. Overrides --model, "
                             "--directions, --lang, --layers, --positions, "
                             "--scales.")
    parser.add_argument("--model_key", type=str, default=None,
                        help="Config entry key (e.g. Qwen3.5-9B). "
                             "Required with --config.")
    parser.add_argument("--langs", type=str, default=None,
                        help="Comma-separated langs for --config mode; "
                             "default = all in the config entry.")
    # Single-run mode (explicit --model / --directions / --lang)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--directions", type=str, default=None,
                        help="Path to directions_{dir_lang}.pt")
    parser.add_argument("--lang", type=str, default=None,
                        choices=sorted(TRANSLATION_TARGETS),
                        help="Eval language.")
    parser.add_argument("--dir_lang", type=str, default=None,
                        help="Label for the directions' source language "
                             "(only used to tag the output dir; defaults to --lang).")
    parser.add_argument("--target_lang", type=str, default=None,
                        help="Override target language "
                             "(defaults to TRANSLATION_TARGETS[--lang]).")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--n", type=int, default=100,
                        help="Max eval examples.")
    parser.add_argument("--split", type=str, default="eval",
                        choices=["extract", "eval", "test"],
                        help="Dataset split to evaluate on. Mini-minus-4 "
                             "ships extract/eval/test; FLORES-minus-4 "
                             "ships only eval.")
    parser.add_argument("--scales", type=float, nargs="+", default=[2.0, 4.0],
                        help="Scales s for add/subtract.")
    parser.add_argument("--positions", type=str, nargs="+",
                        default=["final_source_token", "main_verb"])
    parser.add_argument("--layers", type=int, nargs="+", default=None,
                        help="Layer indices (default: all in directions file).")
    parser.add_argument("--source_region", action="store_true",
                        help="Apply at source-region tokens only "
                             "(source_start:source_end).")
    parser.add_argument("--output_root", type=str, default="outputs")
    parser.add_argument("--data_root", type=str, default="data/mini-minus-4",
                        help="Dataset root: `data/mini-minus-4` (synthetic minpairs) "
                             "or `data/flores-minus-4` (naturalistic; eval-only).")
    parser.add_argument("--output_tag", type=str, default=None,
                        help="Extra tag appended to the output dir name.")
    parser.add_argument("--position_ranges_json", type=str, default=None,
                        help="Path to JSON dict {example_id: [start, end]} "
                             "(end exclusive) selecting clause-level token spans. "
                             "Overrides source_region / single-pos for matched ids. "
                             "Ids not in the dict fall back to the default scope.")
    parser.add_argument("--use_llm_judge", action="store_true",
                        help="Score Criteria 1 (polarity + refusal) via LLM judge "
                             "(Prompt B, blind to direction). On the LLM path, "
                             "flip = eligible ∧ main_flip ∧ ¬refusal ∧ no "
                             "other-clause flip ∧ meaning kept ∧ C2 ∧ C3. Uses "
                             "Prompt A on the baseline for eligibility. Cached "
                             "to outputs/llm_judge_cache/.")
    parser.add_argument("--no_llm_judge", action="store_true",
                        help="Force-disable the LLM judge, overriding the "
                             "flores_minus_4 auto-enable. Use for "
                             "generation-only sweeps that will be rescored "
                             "later with scripts/rescore_intervention_llm.py.")
    parser.add_argument("--judge_model", type=str, default=None,
                        help="Override the model configured in negation.llm_judge.")
    args = parser.parse_args()

    if args.no_llm_judge:
        args.use_llm_judge = False
        print("[info] --no_llm_judge set; skipping LLM judge (generation-only "
              "sweep). Rescore later with scripts/rescore_intervention_llm.py.")
    elif ("flores-minus-4" in args.data_root
          or "flores_minus_4" in args.data_root) and not args.use_llm_judge:
        print("[info] --data_root points at flores-minus-4; enabling "
              "--use_llm_judge (regex Criteria 1 misses ZH 并非 and single-char "
              "compound false-positives).")
        args.use_llm_judge = True

    # config-driven mode
    if args.config:
        if not args.model_key:
            parser.error("--model_key is required with --config")
        import yaml
        cfg = yaml.safe_load(Path(args.config).read_text())
        if args.model_key not in cfg:
            parser.error(f"model_key '{args.model_key}' not in {args.config}; "
                         f"available: {sorted(cfg.keys())}")
        entry = cfg[args.model_key]
        hf_id = entry["hf_id"]
        dir_root = entry["directions_root"]
        cfg_langs = list(entry["langs"].keys())
        langs = args.langs.split(",") if args.langs else cfg_langs
        unknown = [l for l in langs if l not in entry["langs"]]
        if unknown:
            parser.error(f"unknown langs {unknown} for {args.model_key}; "
                         f"available: {sorted(cfg_langs)}")

        bundle = load_model(hf_id, device=args.device)
        decoder_layers = get_decoder_layers(bundle.model)
        for lang in langs:
            peak = entry["langs"][lang]
            _run_lang(args, bundle, decoder_layers,
                      lang=lang, hf_id=hf_id,
                      directions_path=Path(f"{dir_root}/directions_{lang}.pt"),
                      layers=[int(peak["layer"])],
                      scales=[float(peak["scale"])],
                      pos_types=[peak["position"]])
        return

    # single-run mode (explicit --model / --directions / --lang)
    for flag, val in [("--model", args.model),
                      ("--directions", args.directions),
                      ("--lang", args.lang)]:
        if not val:
            parser.error(f"{flag} is required (or use --config + --model_key)")

    bundle = load_model(args.model, device=args.device)
    decoder_layers = get_decoder_layers(bundle.model)
    _run_lang(args, bundle, decoder_layers,
              lang=args.lang, hf_id=args.model,
              directions_path=Path(args.directions),
              layers=args.layers, scales=args.scales,
              pos_types=args.positions)


if __name__ == "__main__":
    main()
