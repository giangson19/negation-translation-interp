"""Isotropic Gaussian null directions for CAA.

For a given (activations_root, lang, layer, position), sample
d ~ N(0, I) at d_model dim, then norm-match to ‖d_CAA‖ where d_CAA
is the cached real direction at that (layer, position).

Writes one file per seed with the same key format as directions_L.pt
so intervention_eval.py loads it directly via --directions.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--activations_root", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--position", default="main_verb")
    ap.add_argument("--n_seeds", type=int, default=5)
    ap.add_argument("--seed_base", type=int, default=0, help="First seed (paper: 0 through 4).")
    ap.add_argument("--out_dir", type=Path, default=None,
                    help="Output directory (default: activations_root).")
    args = ap.parse_args()
    if args.n_seeds < 1:
        ap.error("--n_seeds must be positive")

    root = Path(args.activations_root)
    out_dir = args.out_dir or root
    out_dir.mkdir(parents=True, exist_ok=True)
    key = f"{args.layer}_{args.position}"

    d_cached = torch.load(
        root / f"directions_{args.lang}.pt", map_location="cpu", weights_only=True
    )[key]
    if isinstance(d_cached, dict):
        d_cached = d_cached["direction"]
    d_cached = d_cached.float()
    if d_cached.ndim != 1 or not torch.isfinite(d_cached).all() or d_cached.norm() == 0:
        raise ValueError("Reference direction must be a finite, nonzero vector")
    d_model = d_cached.numel()
    target_norm = d_cached.norm()

    manifest = {
        "lang": args.lang, "layer": args.layer, "position": args.position,
        "d_model": d_model, "target_norm": float(target_norm),
        "seeds": [], "cos_to_real": [],
    }
    for k in range(args.n_seeds):
        seed = args.seed_base + k
        gen = torch.Generator().manual_seed(seed)
        d = torch.randn(d_model, generator=gen)
        d = d * (target_norm / d.norm())
        cos_real = float(d @ d_cached / (d.norm() * d_cached.norm()))
        out = out_dir / f"directions_{args.lang}_gauss_seed{seed:04d}.pt"
        torch.save({key: d}, out)
        manifest["seeds"].append(seed)
        manifest["cos_to_real"].append(cos_real)
        print(f"  seed {seed:04d}: cos(d_gauss, d_CAA)={cos_real:+.4f}  → {out.name}")

    (out_dir / f"gauss_manifest_{args.lang}_L{args.layer}_{args.position}.json").write_text(
        json.dumps(manifest, indent=2))
    print(f"manifest: gauss_manifest_{args.lang}_L{args.layer}_{args.position}.json")


if __name__ == "__main__":
    main()
