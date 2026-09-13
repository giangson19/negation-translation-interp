"""Shared SAE (Sparse Autoencoder) utilities.

Consolidates SAE loading, release constants, and hook factories that were
duplicated across 7+ SAE intervention scripts.

Supports three SAE families with a unified interface (`encode`, `decode`,
`W_dec.data` shaped `[d_sae, d_model]`):

* Gemma Scope 2 (gemma-3-4b-it) via `sae_lens`.
* Qwen SAE-Res (Qwen3.5-9B-Base, W64K, L0=100 TopK) via raw `.pt` files
  downloaded from `Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_100`.
* Llama Scope (meta-llama/Llama-3.1-8B, W32K, JumpReLU, 8x expansion)
  via raw `.safetensors` from
  `fnlp/Llama3_1-8B-Base-LXR-8x/Llama3_1-8B-Base-L{layer}R-8x/checkpoints/final.safetensors`.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

# Gemma Scope 2 release for gemma-3-4b-it residual stream
SAE_RELEASE = "gemma-scope-2-4b-it-res-all"

# Qwen SAE-Res release: TopK SAE, 65536 features, L0=100 hardcoded.
QWEN_SAE_RELEASE = "Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_100"
QWEN_SAE_TOPK = 100

# Llama Scope release: JumpReLU SAE, 32768 features (8x expansion), L0=50.
# Loaded via sae_lens; registered as `llama_scope_lxr_8x` in sae_lens's
# pretrained_saes.yaml with per-layer sae_ids `l{layer}r_8x`.
LLAMA_SAE_RELEASE = "llama_scope_lxr_8x"


class QwenTopKSAE(nn.Module):
    """Adapter wrapping Qwen SAE-Res raw tensors to the sae_lens interface.

    Qwen SAE stores `W_dec` as `(d_model, d_sae)` (col-vector-per-feature).
    We expose `.W_dec.data` as `(d_sae, d_model)` (row-vector-per-feature)
    to match the sae_lens convention that the rest of this codebase uses.
    """

    def __init__(self, W_enc: Tensor, b_enc: Tensor, W_dec: Tensor,
                 b_dec: Tensor, topk: int = QWEN_SAE_TOPK):
        super().__init__()
        self.topk = int(topk)
        self.register_buffer("_W_enc", W_enc.contiguous())            # (d_sae, d_model)
        self.register_buffer("_b_enc", b_enc.contiguous())            # (d_sae,)
        self.register_buffer("_W_dec_rows", W_dec.T.contiguous())     # (d_sae, d_model)
        self.register_buffer("_b_dec", b_dec.contiguous())            # (d_model,)

    class _DecView:
        """Mimic `sae_lens.SAE.W_dec` so `.W_dec.data[fid]` returns a decoder row."""
        def __init__(self, tensor: Tensor):
            self.data = tensor

        @property
        def shape(self):
            return self.data.shape

    @property
    def W_dec(self):
        return QwenTopKSAE._DecView(self._W_dec_rows)

    def encode(self, h: Tensor) -> Tensor:
        pre = h @ self._W_enc.T + self._b_enc                         # (..., d_sae)
        vals, idx = pre.topk(self.topk, dim=-1)
        out = torch.zeros_like(pre)
        out.scatter_(-1, idx, vals)
        return out

    def decode(self, feats: Tensor) -> Tensor:
        return feats @ self._W_dec_rows + self._b_dec                  # (..., d_model)


def _load_qwen_sae(layer: int, device: str) -> QwenTopKSAE:
    from huggingface_hub import hf_hub_download

    fp = hf_hub_download(repo_id=QWEN_SAE_RELEASE, filename=f"layer{layer}.sae.pt")
    blob = torch.load(fp, map_location="cpu", weights_only=True)
    sae = QwenTopKSAE(
        W_enc=blob["W_enc"].float(),
        b_enc=blob["b_enc"].float(),
        W_dec=blob["W_dec"].float(),
        b_dec=blob["b_dec"].float(),
    ).to(device)
    sae.eval()
    return sae


def load_sae(layer: int, device: str, width: str = "16k", l0: str = "small",
             model_name: str | None = None):
    """Load a pre-trained SAE for a given layer.

    Args:
        layer: decoder layer index.
        device: torch device string.
        width: SAE width, e.g. "16k" or "262k". Ignored for Qwen (fixed 64k)
            and Llama Scope (fixed 32k for the 8x release).
        l0: L0 variant, "small" or "big". Ignored for Qwen (fixed TopK=100)
            and Llama Scope (fixed JumpReLU L0≈50).
        model_name: base model identifier (e.g. "Qwen/Qwen3.5-9B-Base",
            "meta-llama/Llama-3.1-8B"). Dispatches to the correct release.

    Returns:
        SAE model in eval mode, exposing `.encode()`, `.decode()`,
        `.W_dec.data` (shape `[d_sae, d_model]`).
    """
    if model_name is not None and model_name.startswith("Qwen/"):
        return _load_qwen_sae(layer, device)

    from sae_lens import SAE

    if model_name is not None and model_name.startswith("meta-llama/"):
        release = LLAMA_SAE_RELEASE
        sae_id = f"l{layer}r_8x"
    else:
        release = SAE_RELEASE
        sae_id = f"layer_{layer}_width_{width}_l0_{l0}"

    sae, _, _ = SAE.from_pretrained_with_cfg_and_sparsity(
        release=release, sae_id=sae_id, device=device,
    )
    sae.eval()
    return sae


