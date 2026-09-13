"""Baseline caching, position resolution, and per-cell intervention evaluation.

Dense and SAE drivers both use load_or_compute_baselines and resolve_positions.
The SAE driver also uses run_intervention_cell; the dense driver keeps its own
loop. For each pair, the runner resolves positions, builds and registers a
hook, generates the translation, removes the hook, and scores the result with
score_example or score_example_llm. A hook factory supplies the intervention,
such as a residual shift or an SAE encode/modify/decode operation.

load_or_compute_baselines reads or writes the positive and negative translations
at the path supplied by the caller. The drivers use:
    outputs/baselines_cache/<model_slug>/baselines_<src>_to_<tgt>_n<N>.jsonl

resolve_positions supports four scopes:
    single_pos     One token selected by single_pos_type from the position map.
    source_region  Source-sentence tokens in [source_start, source_end).
    all_pos        None, telling the hook to apply at every position.
    clause_only    The example's [start, end) token range from position_ranges.
                   Missing ranges fall back to source_region.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

import torch
from tqdm import tqdm

from negation.common import NativePair, save_jsonl
from negation.eval_criteria import (
    CriteriaResult, aggregate_results, score_example, score_example_llm,
)
from negation.generation import generate_from_ids
from negation.modeling import make_chat_ids
from negation.positions import get_position_map


Scope = Literal["single_pos", "source_region", "all_pos", "clause_only"]

VALID_SCOPES = ("single_pos", "source_region", "all_pos", "clause_only")


@dataclass
class Baselines:
    """Unintervened translations of the positive and negative source sentences."""
    pos: str
    neg: str


class PositionUnresolvable(Exception):
    """The requested single-position anchor is missing from the position map.

    Evaluation callers catch this exception and skip the pair.
    """


def load_or_compute_baselines(
    model, tokenizer, device,
    pairs: list[NativePair],
    target_lang: str,
    cache_path: Path,
    generate_fn: Callable | None = None,
    desc: str = "Baselines",
) -> dict[str, Baselines]:
    """Load positive and negative baselines, or generate and save them.

    Cache format: JSONL rows {id, pos_baseline, neg_baseline}. If all eval-pair
    ids are present in the cache, the file is reused as-is.

    `generate_fn(model, tokenizer, ids, device) -> str` defaults to
    `generate_from_ids`.
    """
    if generate_fn is None:
        generate_fn = generate_from_ids

    eval_ids = {p.id for p in pairs}
    baselines: dict[str, Baselines] = {}

    if cache_path.exists():
        with cache_path.open() as f:
            cached = {row["id"]: row
                      for row in (json.loads(line) for line in f)}
        if eval_ids.issubset(cached.keys()):
            for pid in eval_ids:
                row = cached[pid]
                baselines[pid] = Baselines(pos=row["pos_baseline"],
                                           neg=row["neg_baseline"])
            print(f"  Reusing cached baselines: {cache_path}")
            return baselines

    print(f"  Generating baselines ({len(pairs)} pairs) → {cache_path}")
    for pair in tqdm(pairs, desc=desc, unit="ex"):
        pos_ids = make_chat_ids(tokenizer, pair.positive, lang=target_lang)
        neg_ids = make_chat_ids(tokenizer, pair.negative, lang=target_lang)
        baselines[pair.id] = Baselines(
            pos=generate_fn(model, tokenizer, pos_ids, device),
            neg=generate_fn(model, tokenizer, neg_ids, device),
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    save_jsonl(cache_path, [
        {"id": pid, "pos_baseline": bl.pos, "neg_baseline": bl.neg}
        for pid, bl in baselines.items()
    ])
    return baselines


def resolve_positions(
    pair: NativePair,
    sent: str,
    tokenizer,
    target_lang: str,
    source_lang: str,
    scope: Scope,
    *,
    single_pos_type: str | None = None,
    position_ranges: dict[str, tuple[int, int]] | None = None,
    pair_negative: str | None = None,
) -> list[int] | None:
    """Return token positions for this pair and scope; None means all positions.

    Args:
        sent: the input sentence (pair.positive for addition, pair.negative
            for removal).
        single_pos_type: pmap key (e.g. "main_verb", "final_source_token")
            used when scope == "single_pos".
        position_ranges: {example_id: (start, end)} used when
            scope == "clause_only". Missing ids fall back to source_region.
        pair_negative: the negative sentence, passed into `get_position_map`
            for main_verb alignment when `sent` is the positive.

    Raises:
        PositionUnresolvable if scope == "single_pos" and single_pos_type is
        not present in pmap.
    """
    if scope == "all_pos":
        return None

    if scope == "clause_only" and position_ranges and pair.id in position_ranges:
        s, e = position_ranges[pair.id]
        return list(range(int(s), int(e)))

    pmap = get_position_map(
        tokenizer, sent, target_prefix="",
        lang=target_lang, source_lang=source_lang,
        pair_negative=pair_negative,
    )

    if scope == "single_pos":
        if single_pos_type is None:
            raise ValueError("single_pos scope requires single_pos_type")
        if single_pos_type == "target_prefix_last":
            return [len(pmap["prompt_ids"]) - 1]
        pos = pmap.get(single_pos_type)
        if pos is None:
            raise PositionUnresolvable(
                f"pmap has no '{single_pos_type}' for pair {pair.id}")
        return [int(pos)]

    # source_region, or clause_only fallback
    src_start = pmap.get("source_start", 0)
    src_end = pmap.get("source_end",
                       pmap.get("final_source_token", 10) + 1)
    return list(range(src_start, src_end))


def run_intervention_cell(
    *,
    model, tokenizer, decoder_layers, device,
    layer: int,
    pairs: list[NativePair],
    baselines: dict[str, Baselines],
    hook_factory: Callable[[list[int] | None], object],
    direction: Literal["addition", "removal"],
    target_lang: str,
    source_lang: str,
    scope: Scope,
    single_pos_type: str | None = None,
    position_ranges: dict[str, tuple[int, int]] | None = None,
    use_persistent: bool = False,
    scale: float | None = None,
    position_type_label: str = "",
    condition: str = "",
    use_llm_judge: bool = False,
    judge_model: str | None = None,
    early_stop_n: int = 0,
    generate_fn: Callable | None = None,
    generate_persistent_fn: Callable | None = None,
    use_positive_source: bool | None = None,
) -> tuple[dict, list[CriteriaResult]]:
    """Evaluate one intervention configuration and return (summary, results).

    hook_factory(positions) builds the forward hook for each pair at layer.
    Positions are token indices, or None to apply at all positions. The hook
    is removed after generation, including when generation raises an error.

    `use_positive_source` overrides the default source-side of the pair:
        None (default): positive for addition, negative for removal
        True:  always pair.positive
        False: always pair.negative
    """
    if generate_fn is None:
        generate_fn = generate_from_ids
    if use_persistent and generate_persistent_fn is None:
        from negation.sae_interventions import generate_persistent
        generate_persistent_fn = generate_persistent

    if scope not in VALID_SCOPES:
        raise ValueError(f"scope must be one of {VALID_SCOPES}, got {scope!r}")

    if use_positive_source is None:
        use_positive_source = direction == "addition"

    combo_results: list[CriteriaResult] = []
    n_flips = 0

    for pair in pairs:
        bl = baselines[pair.id]
        if use_positive_source:
            sent = pair.positive
            baseline_txt = bl.pos
            opposite_txt = bl.neg
            pair_negative_for_pmap = pair.negative
        else:
            sent = pair.negative
            baseline_txt = bl.neg
            opposite_txt = bl.pos
            pair_negative_for_pmap = None

        try:
            positions = resolve_positions(
                pair, sent, tokenizer, target_lang, source_lang, scope,
                single_pos_type=single_pos_type,
                position_ranges=position_ranges,
                pair_negative=pair_negative_for_pmap,
            )
        except PositionUnresolvable:
            continue

        hook = hook_factory(positions)
        handle = decoder_layers[layer].register_forward_hook(hook)
        try:
            chat_ids = make_chat_ids(tokenizer, sent, lang=target_lang)
            if use_persistent:
                intervened = generate_persistent_fn(
                    model, tokenizer, chat_ids, device)
            else:
                intervened = generate_fn(
                    model, tokenizer, chat_ids, device)
        finally:
            handle.remove()

        if use_llm_judge:
            result = score_example_llm(
                example_id=pair.id, direction=direction,
                source=sent,
                main_clause=getattr(pair, "main_clause", "") or sent,
                baseline=baseline_txt, intervened=intervened,
                opposite_baseline=opposite_txt,
                target_lang=target_lang, layer=layer,
                scale=(scale if scale is not None else 0.0),
                position_type=position_type_label,
                condition=condition,
                judge_model=judge_model,
            )
        else:
            result = score_example(
                example_id=pair.id, direction=direction,
                source=sent, baseline=baseline_txt,
                intervened=intervened, opposite_baseline=opposite_txt,
                target_lang=target_lang, layer=layer,
                scale=(scale if scale is not None else 0.0),
                position_type=position_type_label,
                condition=condition,
            )
        combo_results.append(result)
        if result.criteria1_pass:
            n_flips += 1
        if early_stop_n > 0 and len(combo_results) == early_stop_n and n_flips == 0:
            break

    return aggregate_results(combo_results), combo_results
