"""Residual addition/subtraction hooks for decoder-layer outputs."""
from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

from negation.modeling import _get_hidden_states, _replace_hidden_states


def make_direction_hook(
    d_vec: Tensor,
    mode: str,
    scale: float,
    device: str,
    positions: list[int] | None = None,
) -> Callable:
    """Shift selected token positions; None applies to the entire sequence."""
    if mode not in ("add", "subtract"):
        raise ValueError(f"Unknown mode: {mode!r}. Expected 'add' or 'subtract'.")

    d_gpu = d_vec.to(device)
    sign = 1.0 if mode == "add" else -1.0

    def hook_fn(_m, _i, out):
        hs = _get_hidden_states(out)
        delta = (sign * scale * d_gpu).to(hs.dtype)
        if positions is not None:
            new_hs = hs.clone()
            for p in positions:
                if 0 <= p < hs.shape[1]:
                    new_hs[:, p, :] += delta
            return _replace_hidden_states(out, new_hs)
        else:
            return _replace_hidden_states(out, hs + delta.unsqueeze(0).unsqueeze(0))

    return hook_fn


