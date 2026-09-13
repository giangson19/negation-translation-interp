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


def make_rank_k_ablation_hook(
    pc_directions: Tensor,
    mu_pos_projections: Tensor,
    lam: float,
    device: str,
    positions: list[int] | None = None,
) -> Callable:
    """Rank-k mean-target ablation: project out top-k PCs toward positive mean.

    Args:
        pc_directions: (k, D) unit-norm PC directions.
        mu_pos_projections: (k,) mean positive projection onto each PC.
        lam: interpolation factor (1.0 = exact correction).
        device: torch device.
        positions: token positions to modify. None = all positions.
    """
    pcs = pc_directions.to(device)   # (k, D)
    mus = mu_pos_projections.to(device)  # (k,)

    def hook_fn(_m, _i, out):
        hs = _get_hidden_states(out)
        pcs_d = pcs.to(hs.dtype)
        mus_d = mus.to(hs.dtype)
        projs = hs @ pcs_d.T                     # (B, seq, k)
        deltas = (projs - mus_d) * lam            # (B, seq, k)
        correction = deltas @ pcs_d               # (B, seq, D)
        if positions is not None:
            new_hs = hs.clone()
            for p in positions:
                if p < hs.shape[1]:
                    new_hs[:, p, :] = hs[:, p, :] - correction[:, p, :]
            return _replace_hidden_states(out, new_hs)
        else:
            return _replace_hidden_states(out, hs - correction)

    return hook_fn


# Patching hooks

def make_patch_hook(
    patch_vec: Tensor,
    pos_idx: int,
    device: str,
) -> Callable:
    """Replace hidden state at a single position with a captured vector.

    Only applies on the prefill pass (full sequence), not during KV-cache
    generation steps (seq_len <= pos_idx).
    """
    vec_gpu = patch_vec.to(device)
    p = int(pos_idx)

    def hook_fn(_m, _i, out):
        hs = _get_hidden_states(out)
        if hs.shape[1] <= p:
            return out  # generation step, skip
        new_hs = hs.clone()
        new_hs[:, p, :] = vec_gpu.to(hs.dtype)
        return _replace_hidden_states(out, new_hs)

    return hook_fn


def make_allpos_patch_hook(
    pos_hs: Tensor,
    neg_src_start: int,
    neg_src_end: int,
    pos_src_start: int,
    pos_src_end: int,
    device: str,
) -> tuple[Callable, int]:
    """Replace all source-region positions in a negative sentence with
    corresponding positions from a positive sentence.

    Alignment: start-aligned up to min(pos_src_len, neg_src_len).
    Returns (hook_fn, patch_len).
    """
    pos_hs_gpu = pos_hs.to(device)
    pos_src_len = pos_src_end - pos_src_start
    neg_src_len = neg_src_end - neg_src_start
    patch_len = min(pos_src_len, neg_src_len)

    def hook_fn(_m, _i, out):
        hs = _get_hidden_states(out)
        if hs.shape[1] <= neg_src_end:
            return out  # generation step
        new_hs = hs.clone()
        new_hs[0, neg_src_start:neg_src_start + patch_len, :] = \
            pos_hs_gpu[pos_src_start:pos_src_start + patch_len, :].to(hs.dtype)
        return _replace_hidden_states(out, new_hs)

    return hook_fn, patch_len


def make_capture_hook(storage: dict, key: str = "hs") -> Callable:
    """Forward hook that captures the full hidden state tensor.

    Usage:
        captured = {}
        h = layer.register_forward_hook(make_capture_hook(captured))
        model(input_ids=...)
        h.remove()
        hidden = captured["hs"]  # (seq_len, D)
    """
    def hook_fn(_m, _i, out):
        hs = _get_hidden_states(out)
        storage[key] = hs[0].detach().clone()

    return hook_fn


# Head ablation hooks (pre-hooks on o_proj)

def make_head_zero_hook(
    head_idx: int,
    head_dim: int,
    target_pos: int | None = None,
) -> Callable:
    """Pre-hook on o_proj that zeros a single head's slice.

    Args:
        head_idx: which head to zero.
        head_dim: per-head dimension.
        target_pos: position to zero at. None = all positions.
    """
    start = head_idx * head_dim
    end = start + head_dim

    def hook_fn(module, args):
        x = args[0]
        if target_pos is not None and target_pos >= x.shape[1]:
            return args
        x_new = x.clone()
        if target_pos is not None:
            x_new[:, target_pos, start:end] = 0.0
        else:
            x_new[:, :, start:end] = 0.0
        return (x_new,) + args[1:]

    return hook_fn


def make_multi_head_zero_hook(
    head_indices: list[int],
    head_dim: int,
    target_pos: int | None = None,
) -> Callable:
    """Pre-hook on o_proj that zeros multiple heads.

    Args:
        head_indices: list of head indices to zero.
        head_dim: per-head dimension.
        target_pos: position to zero at. None = all positions.
    """
    slices = [(h * head_dim, (h + 1) * head_dim) for h in head_indices]

    def hook_fn(module, args):
        x = args[0]
        if target_pos is not None and target_pos >= x.shape[1]:
            return args
        x_new = x.clone()
        for s, e in slices:
            if target_pos is not None:
                x_new[:, target_pos, s:e] = 0.0
            else:
                x_new[:, :, s:e] = 0.0
        return (x_new,) + args[1:]

    return hook_fn
