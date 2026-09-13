"""Build the `v_not` unembedding-average control direction.

`v_not` is the mean of the model's output-embedding rows for a short list of
multilingual negation tokens (` not`, ` không`, `不`, ...), norm-calibrated
to ‖d̂_layer_en_np‖ so scale settings compare fairly against the dense
diff-in-means direction.

Emits two directions_*.pt files, each keyed by "{layer}_main_verb" so they
plug straight into intervention_eval.py:

  directions_notavg_L<layer>_raw.pt  — unnormalized v_not.
  directions_notavg_L<layer>.pt      — v_not scaled to ‖d̂_layer_en_np‖.

Usage:
    python scripts/ablations/build_v_not_control.py \\
        --model google/gemma-3-4b-it --layer 10 \\
        --dir_pt_dir outputs/activations/gemma-3-4b-it/<timestamp> \\
        --out_dir outputs/analyses/comparison_directions
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


NEG_WORDS_MULTI = [
    " not", " no", " never",
    " không",
    " pas",
    "不", "没有",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-3-4b-it",
                    help="HF model id whose output embeddings define v_not.")
    ap.add_argument("--layer", type=int, default=10,
                    help="Layer used only for the norm anchor "
                         "‖d̂_layer_en_np‖ and the output key.")
    ap.add_argument("--dir_pt_dir", required=True,
                    help="Directory containing directions_en.pt (from "
                         "collect_activations.py).")
    ap.add_argument("--out_dir", default="outputs/analyses/comparison_directions")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    dir_pt_dir = Path(args.dir_pt_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    d_hat_en = torch.load(dir_pt_dir / "directions_en.pt", map_location="cpu",
                          weights_only=False)[f"{args.layer}_main_verb"].float()
    ref_norm = float(d_hat_en.norm())
    print(f"‖d̂_L{args.layer}_en_np‖ = {ref_norm:.3f}  (reference norm)")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32, device_map={"": args.device})
    W_U = model.get_output_embeddings().weight.detach().to("cpu", torch.float32)

    tok_info = []
    vecs = []
    for w in NEG_WORDS_MULTI:
        ids = tok.encode(w, add_special_tokens=False)
        if len(ids) != 1:
            tok_info.append({"tok": w, "ids": ids, "used": False})
            continue
        tid = ids[0]
        vecs.append(W_U[tid])
        tok_info.append({"tok": w, "id": tid,
                         "norm": round(W_U[tid].norm().item(), 4),
                         "used": True})
    v_not = torch.stack(vecs).mean(dim=0)
    v_not_norm_raw = float(v_not.norm())
    print(f"\nv_not (mean of {len(vecs)} unembedding rows): raw ‖·‖ = {v_not_norm_raw:.3f}")
    for ti in tok_info:
        print(f"    {ti}")

    key = f"{args.layer}_main_verb"
    torch.save({key: v_not}, out_dir / f"directions_notavg_L{args.layer}_raw.pt")

    v_not_calib = v_not * (ref_norm / v_not_norm_raw)
    torch.save({key: v_not_calib}, out_dir / f"directions_notavg_L{args.layer}.pt")
    print(f"v_not calibrated: ‖·‖={v_not_calib.norm().item():.3f} (== ref)")

    def cos(a, b):
        return float(torch.nn.functional.cosine_similarity(a, b, dim=0))
    meta = {
        "model": args.model,
        "layer": args.layer,
        "reference_norm_dhat_en_np": round(ref_norm, 4),
        "not_tokens": tok_info,
        "not_norm_raw": round(v_not_norm_raw, 4),
        "cos_v_not_vs_dhat_en_np": round(cos(v_not, d_hat_en), 4),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print("\nMeta:")
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"\nWrote to {out_dir}/")


if __name__ == "__main__":
    main()
