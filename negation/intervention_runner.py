"""Baseline caching, token scopes, and SAE intervention evaluation."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

from tqdm import tqdm

from negation.common import NativePair, save_jsonl
from negation.eval_criteria import (
    CriteriaResult, aggregate_results, score_example, score_example_llm,
)
from negation.generation import generate_from_ids
from negation.modeling import make_chat_ids
from negation.positions import get_position_map


Scope = Literal["single_pos", "source_region", "clause_only"]

VALID_SCOPES = ("single_pos", "source_region", "clause_only")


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
    """Cache baselines by pair contents, target language, and prompt token IDs."""
    if generate_fn is None:
        generate_fn = generate_from_ids

    prompts = {
        p.id: (make_chat_ids(tokenizer, p.positive, lang=target_lang),
               make_chat_ids(tokenizer, p.negative, lang=target_lang))
        for p in pairs
    }
    signature = json.dumps([
        (p.id, p.positive, p.negative, target_lang, prompts[p.id]) for p in pairs
    ], ensure_ascii=False).encode()
    digest = hashlib.sha256(signature).hexdigest()[:16]
    cache_path = cache_path.with_name(f"{cache_path.stem}_{digest}{cache_path.suffix}")
    eval_ids = set(prompts)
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
        pos_ids, neg_ids = prompts[pair.id]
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
    """Resolve a scope to prompt positions; invalid clause ranges are errors."""
    if scope not in VALID_SCOPES:
        raise ValueError(f"Unknown scope: {scope}")
    if scope == "clause_only" and (not position_ranges or pair.id not in position_ranges):
        raise ValueError(f"Missing clause token range for {pair.id}")

    pmap = get_position_map(
        tokenizer, sent, target_prefix="",
        lang=target_lang, source_lang=source_lang,
        pair_negative=pair_negative,
    )

    if scope == "clause_only":
        start, end = position_ranges[pair.id]
        if not pmap["source_start"] <= start < end <= pmap["source_end"]:
            raise ValueError(f"Clause token range {(start, end)} is outside the source for {pair.id}")
        return list(range(start, end))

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

    return list(range(pmap["source_start"], pmap["source_end"]))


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
    scale: float | None = None,
    position_type_label: str = "",
    condition: str = "",
    use_llm_judge: bool = False,
    judge_model: str | None = None,
    generate_fn: Callable | None = None,
) -> tuple[dict, list[CriteriaResult]]:
    """Evaluate one intervention configuration and return (summary, results).

    hook_factory(positions) builds the forward hook for each pair at layer.
    The hook is removed after generation, including when generation raises.
    """
    if generate_fn is None:
        generate_fn = generate_from_ids

    if scope not in VALID_SCOPES:
        raise ValueError(f"scope must be one of {VALID_SCOPES}, got {scope!r}")

    use_positive_source = direction == "addition"

    combo_results: list[CriteriaResult] = []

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
            intervened = generate_fn(model, tokenizer, chat_ids, device)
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

    return aggregate_results(combo_results), combo_results
