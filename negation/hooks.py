"""Unified hook factories for decoder-only model interventions.

All hooks operate on layer forward outputs via PyTorch's register_forward_hook
(or register_forward_pre_hook for head ablation). They use the shared
_get_hidden_states / _replace_hidden_states helpers from negation.modeling.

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
    mu_pos_dot_d: float = 0.0,
) -> Callable:
    """Unified hook for direction-based interventions.

    Args:
        d_vec: direction vector (not necessarily unit-norm).
        mode: one of "add", "subtract", "mean_target", "zero_ablation".
        scale: scalar multiplier (used as ``s`` for add/subtract,
               as ``lambda`` for mean_target/zero_ablation).
        device: torch device string.
        positions: token positions to modify. None = all positions.
        mu_pos_dot_d: mean projection of positive examples onto d_hat
                      (only used for mean_target mode).

    Modes:
        add:          h' = h + s * d
        subtract:     h' = h - s * d
        mean_target:  h' = h - lambda * ((h . d_hat) - mu_pos) * d_hat
        zero_ablation: h' = h - lambda * (h . d_hat) * d_hat
    """
    if mode in ("add", "subtract"):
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

    elif mode in ("mean_target", "zero_ablation"):
        d_hat = (d_vec / d_vec.norm()).to(device)
        mu = 0.0 if mode == "zero_ablation" else mu_pos_dot_d
        mu_t = torch.tensor(mu, device=device, dtype=torch.float32)
        lam = scale  # scale acts as lambda for ablation modes

        def hook_fn(_m, _i, out):
            hs = _get_hidden_states(out)
            d = d_hat.to(hs.dtype)
            m = mu_t.to(hs.dtype)
            proj = hs @ d                                    # (B, seq)
            correction = (proj - m).unsqueeze(-1) * d * lam  # (B, seq, D)
            if positions is not None:
                new_hs = hs.clone()
                for p in positions:
                    if p < hs.shape[1]:
                        new_hs[:, p, :] = hs[:, p, :] - correction[:, p, :]
                return _replace_hidden_states(out, new_hs)
            else:
                return _replace_hidden_states(out, hs - correction)

        return hook_fn

    else:
        raise ValueError(f"Unknown mode: {mode!r}. "
                         "Expected 'add', 'subtract', 'mean_target', or 'zero_ablation'.")


