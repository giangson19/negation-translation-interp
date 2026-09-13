"""SAE intervention primitives: hooks and diff-in-means feature selection.

The per-pair eval loop (register hook → generate → score) lives in
`negation.intervention_runner` and is shared with the dense-direction script.
"""
from __future__ import annotations

import torch

from negation.modeling import (
    _get_hidden_states,
    _replace_hidden_states,
    _strip_think_blocks,
)
from negation.positions import get_position_map
from tqdm import tqdm


def generate_persistent(model, tokenizer, ids, device, max_new_tokens=64):
    """Generate with use_cache=False so hooks fire on every autoregressive step."""
    t = torch.tensor([ids], device=device)
    with torch.no_grad():
        out = model.generate(t, do_sample=False, max_new_tokens=max_new_tokens,
                             use_cache=False)
    text = tokenizer.decode(out[0][len(ids):], skip_special_tokens=True).strip()
    return _strip_think_blocks(text)


def make_sae_hook(sae, feature_ids, mode, positions=None,
                  target_values=None, multiplier=1.0):
    """Unified SAE hook: encode → modify features → decode + error.

    Args:
        sae: loaded SAE model.
        feature_ids: feature indices to modify.
        mode: "zero" (ablate), "clamp" (set to target_values), "multiply" (scale).
        positions: list of token positions to modify, or None for all.
        target_values: dict {fid: value} for clamp mode.
        multiplier: scaling factor for multiply mode.
    """
    fids = torch.tensor(feature_ids) if isinstance(feature_ids, list) else feature_ids

    def hook_fn(_m, _i, out):
        hs = _get_hidden_states(out)
        new_hs = hs.clone()

        if positions is not None:
            valid_pos = [p for p in positions if p < hs.shape[1]]
            if not valid_pos:
                return out
            idx = torch.tensor(valid_pos, device=hs.device)
            src = new_hs[:, idx, :].float()
        else:
            src = new_hs.float()

        with torch.no_grad():
            feats = sae.encode(src)
            recon = sae.decode(feats)
            error = src - recon

            feats_mod = feats.clone()
            if mode == "zero":
                feats_mod[:, :, fids] = 0.0
            elif mode == "clamp":
                for fid in feature_ids:
                    feats_mod[:, :, fid] = target_values[fid]
            elif mode == "multiply":
                feats_mod[:, :, fids] *= multiplier

            new_src = sae.decode(feats_mod) + error

        if positions is not None:
            new_hs[:, idx, :] = new_src.to(hs.dtype)
        else:
            new_hs = new_src.to(hs.dtype)

        return _replace_hidden_states(out, new_hs)
    return hook_fn


def make_bridge_hook(sae, positions=None):
    """Bridge test: SAE encode→decode + error, no feature modification.

    Must reproduce the original hidden states (within float precision).
    Any performance drop = SAE reconstruction error is too large.
    """
    def hook_fn(_m, _i, out):
        hs = _get_hidden_states(out)
        new_hs = hs.clone()

        if positions is not None:
            valid_pos = [p for p in positions if p < hs.shape[1]]
            if not valid_pos:
                return out
            idx = torch.tensor(valid_pos, device=hs.device)
            src = new_hs[:, idx, :].float()
        else:
            src = new_hs.float()

        with torch.no_grad():
            feats = sae.encode(src)
            recon = sae.decode(feats)
            error = src - recon
            new_src = recon + error  # should ≈ src

        if positions is not None:
            new_hs[:, idx, :] = new_src.to(hs.dtype)
        else:
            new_hs = new_src.to(hs.dtype)

        return _replace_hidden_states(out, new_hs)
    return hook_fn


def make_decoder_vector_hook(sae, feature_ids, scale, direction, positions=None,
                              weights=None):
    """Subtract or add scaled decoder vectors directly in residual space.

    Unweighted (weights=None):
        h += sign * scale * sum(W_dec[fid] for fid in feature_ids)
    Weighted (weights=list/tensor of per-feature coefficients, same length as
    feature_ids — e.g. diff-in-means δ[f] at NP):
        h += sign * scale * sum(weights[i] * W_dec[feature_ids[i]])
    The weighted variant approximates the SAE reconstruction of the dense
    residual delta (`d_hat_np`) using the selected top-K features, so `scale`
    is directly comparable to the dense addition scale.
    No SAE encode/decode — operates directly on hidden states.
    """
    with torch.no_grad():
        W_dec = sae.W_dec.data.float()
        rows = W_dec[feature_ids]  # (K, d_model)
        if weights is None:
            combined = rows.sum(dim=0)
        else:
            w = torch.as_tensor(weights, dtype=torch.float32, device=rows.device)
            combined = (w.unsqueeze(1) * rows).sum(dim=0)
        if direction == "subtract":
            delta = -scale * combined
        else:
            delta = scale * combined

    def hook_fn(_m, _i, out):
        hs = _get_hidden_states(out)
        new_hs = hs.clone()

        if positions is not None:
            valid_pos = [p for p in positions if p < hs.shape[1]]
            if not valid_pos:
                return out
            for p in valid_pos:
                new_hs[:, p, :] = (new_hs[:, p, :].float() + delta.to(new_hs.device)).to(hs.dtype)
        else:
            new_hs = (new_hs.float() + delta.to(new_hs.device).unsqueeze(0).unsqueeze(0)).to(hs.dtype)

        return _replace_hidden_states(out, new_hs)
    return hook_fn


def _collect_sae_acts(sae, model, tokenizer, decoder_layers, device,
                       layer, pairs, target_lang, source_lang,
                       select_position, residual_cache=None,
                       desc="collect"):
    """Return (neg_acts, pos_acts), each [N, F] SAE-encoded activations at
    (layer, select_position) for the negative and positive prompts.

    Fast path — if `residual_cache` is provided (dict keyed by
    `{pair.id}_{positive|negative}` → {`layer_{L}_{pos}`: tensor}):
        look up cached residuals, stack, and batch-encode through the SAE
        in a single call. No model forward passes.

    Slow path — install a per-layer capture hook and forward each prompt.
    """
    if residual_cache is not None:
        key = f"layer_{layer}_{select_position}"
        missing = [p.id for p in pairs
                   if key not in residual_cache.get(f"{p.id}_negative", {})
                   or key not in residual_cache.get(f"{p.id}_positive", {})]
        if missing:
            raise KeyError(
                f"residual_cache missing '{key}' for {len(missing)} pairs "
                f"(first 5: {missing[:5]}). Re-extract residuals with the "
                f"latest positions.py — do not silently drop data.")
        neg_res = torch.stack([residual_cache[f"{p.id}_negative"][key]
                               for p in pairs])
        pos_res = torch.stack([residual_cache[f"{p.id}_positive"][key]
                               for p in pairs])
        neg_res = neg_res.to(device).float()
        pos_res = pos_res.to(device).float()
        with torch.no_grad():
            neg_acts = sae.encode(neg_res).cpu()
            pos_acts = sae.encode(pos_res).cpu()
        return neg_acts, pos_acts

    neg_list, pos_list = [], []
    capture = {}

    def hook_fn(_m, _i, out):
        hs = _get_hidden_states(out)
        with torch.no_grad():
            capture["acts"] = sae.encode(hs[0].float())
        return out

    handle = decoder_layers[layer].register_forward_hook(hook_fn)
    try:
        for pair in tqdm(pairs, desc=f"  {desc} L{layer}", leave=False):
            pmap_neg = get_position_map(tokenizer, pair.negative, target_prefix="",
                                        lang=target_lang, source_lang=source_lang)
            pmap_pos = get_position_map(tokenizer, pair.positive, target_prefix="",
                                        lang=target_lang, source_lang=source_lang,
                                        pair_negative=pair.negative)
            with torch.no_grad():
                model(torch.tensor([pmap_neg["prompt_ids"]], device=device))
            neg_list.append(capture["acts"][pmap_neg[select_position]].cpu())
            with torch.no_grad():
                model(torch.tensor([pmap_pos["prompt_ids"]], device=device))
            pos_list.append(capture["acts"][pmap_pos[select_position]].cpu())
    finally:
        handle.remove()

    return torch.stack(neg_list), torch.stack(pos_list)


def select_features_dim(sae, model, tokenizer, decoder_layers, device,
                        layer, pairs, target_lang, source_lang, top_k=100,
                        select_position="final_source_token",
                        residual_cache=None):
    """Diff-in-means in SAE space at `select_position` (fst or main_verb)."""
    neg_acts, pos_acts = _collect_sae_acts(
        sae, model, tokenizer, decoder_layers, device,
        layer, pairs, target_lang, source_lang, select_position,
        residual_cache=residual_cache, desc="DIM collect",
    )
    delta = neg_acts.mean(0) - pos_acts.mean(0)
    topk_vals, topk_idx = delta.topk(min(top_k, len(delta)))
    return topk_idx.tolist(), {
        "method": "dim",
        "select_position": select_position,
        "used_cache": residual_cache is not None,
        "top_deltas": topk_vals.tolist()[:20],
    }


