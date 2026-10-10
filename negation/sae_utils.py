"""Load Gemma, Qwen, and Llama sparse autoencoders."""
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
    """Adapter for the raw Qwen SAE-Res weights."""

    def __init__(self, W_enc: Tensor, b_enc: Tensor, W_dec: Tensor,
                 b_dec: Tensor, topk: int = QWEN_SAE_TOPK):
        super().__init__()
        self.topk = int(topk)
        self.register_buffer("_W_enc", W_enc.contiguous())            # (d_sae, d_model)
        self.register_buffer("_b_enc", b_enc.contiguous())            # (d_sae,)
        self.register_buffer("_W_dec_rows", W_dec.T.contiguous())     # (d_sae, d_model)
        self.register_buffer("_b_dec", b_dec.contiguous())            # (d_model,)

    @property
    def W_dec(self):
        return self._W_dec_rows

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
    """Load the SAE for a model and layer."""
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


