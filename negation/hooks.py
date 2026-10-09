"""Direction-intervention hooks for decoder-layer forward outputs.

Hooks support tensor and tuple outputs through negation.modeling helpers.

Position convention:
    positions: list[int]  → apply only at those token positions
    positions: None        → apply at ALL positions (broadcasts across sequence)
"""
from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

from negation.modeling import _get_hidden_states, _replace_hidden_states


# Direction hooks (addition / subtraction / ablation)

def make_direction_hook(
    d_vec: Tensor,
    mode: str,
    scale: float,
    device: str,
    positions: list[int] | None = None,
) -> Callable:
    """Unified hook for direction-based interventions.

    Args:
        d_vec: direction vector (not necessarily unit-norm).
        mode: one of "add", "subtract".
        scale: scalar multiplier `s`.
        device: torch device string.
        positions: token positions to modify. None = all positions.

    Modes:
        add:      h' = h + s * d
        subtract: h' = h - s * d
    """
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
                if p < hs.shape[1]:
                    new_hs[:, p, :] += delta
            return _replace_hidden_states(out, new_hs)
        else:
            return _replace_hidden_states(out, hs + delta.unsqueeze(0).unsqueeze(0))

    return hook_fn


