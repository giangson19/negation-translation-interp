"""Greedy translation generation from chat-template token IDs."""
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
    """Decode only new tokens and remove completed thinking blocks."""
    gen_t = torch.tensor([token_ids], device=device)
    with torch.no_grad():
        out = model.generate(gen_t, do_sample=False, max_new_tokens=max_new_tokens)
    text = tokenizer.decode(out[0][len(token_ids):], skip_special_tokens=True).strip()
    return _strip_think_blocks(text)
