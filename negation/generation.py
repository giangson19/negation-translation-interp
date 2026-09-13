"""Shared generation wrapper for decoder-only models."""
from __future__ import annotations

import torch

from negation.modeling import _strip_think_blocks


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
