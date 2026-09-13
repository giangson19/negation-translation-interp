"""Shared generation and baseline computation for decoder-only models.

Consolidates the generate() wrapper and baseline loop that were duplicated
across 17+ intervention scripts.
"""
from __future__ import annotations

import torch
from tqdm import tqdm

from negation.common import NativePair
from negation.modeling import _strip_think_blocks, make_chat_ids


def generate_from_ids(
    model,
    tokenizer,
    token_ids: list[int],
    device: str,
    max_new_tokens: int = 64,
) -> str:
    """Generate text from pre-built chat-template token IDs.

    Args:
        model: HuggingFace causal LM.
        tokenizer: corresponding tokenizer.
        token_ids: list of input token IDs (from make_chat_ids).
        device: torch device string.
        max_new_tokens: generation length cap.

    Returns:
        Generated text with thinking blocks stripped.
    """
    gen_t = torch.tensor([token_ids], device=device)
    with torch.no_grad():
        out = model.generate(gen_t, do_sample=False, max_new_tokens=max_new_tokens)
    text = tokenizer.decode(out[0][len(token_ids):], skip_special_tokens=True).strip()
    return _strip_think_blocks(text)


def compute_baselines(
    model,
    tokenizer,
    device: str,
    pairs: list[NativePair],
    target_lang: str,
    max_new_tokens: int = 64,
    desc: str = "Baselines",
) -> dict[str, dict[str, str]]:
    """Compute baseline translations for positive and negative sentences.

    Args:
        model: HuggingFace causal LM.
        tokenizer: corresponding tokenizer.
        device: torch device string.
        pairs: list of NativePair objects.
        target_lang: target language code for translation prompt.
        max_new_tokens: generation length cap.
        desc: tqdm progress bar description.

    Returns:
        Dict mapping pair.id to {"positive_baseline": str, "negative_baseline": str}.
    """
    baselines = {}
    for pair in tqdm(pairs, desc=desc, unit="ex"):
        pos_ids = make_chat_ids(tokenizer, pair.positive, lang=target_lang)
        neg_ids = make_chat_ids(tokenizer, pair.negative, lang=target_lang)
        baselines[pair.id] = {
            "positive_baseline": generate_from_ids(model, tokenizer, pos_ids, device,
                                                   max_new_tokens=max_new_tokens),
            "negative_baseline": generate_from_ids(model, tokenizer, neg_ids, device,
                                                   max_new_tokens=max_new_tokens),
        }
    return baselines
