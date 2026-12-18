"""Heatmaps of the subspace cores C, one panel per matrix.

Each eligible matrix is reparameterised as W = W_0 + U C V^T, and C is the only tensor training
touches, so these blocks are the whole task vector in the coordinates the method chose for it.

The indices are not arbitrary. `top_directions` orders the bases by descending generalised
eigenvalue, so row/column 0 is the most task-selective direction relative to the reference set and
k-1 the least. Energy near the top-left means the expert used the directions the criterion ranked
highest; energy spread toward the bottom-right means it needed the tail, where `lam_cut` already
reports selectivity near chance.

Colour is diverging because the quantity is: C initialises at exactly zero and moves both ways, so
zero is a real midpoint rather than an artefact of the range. Two hues, neutral centre, limits
symmetric about zero and shared across every panel -- a sequential or rainbow map would impose a
direction on a signed quantity and destroy the sign structure.

    python slurm/plot_cores.py --ckpt .../GTSRB/subspace_last_ep.pt --out cores_GTSRB.png
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

BLOCK_KINDS = ("in_proj_weight", "out_proj.weight", "c_fc.weight", "c_proj.weight")
KIND_LABEL = {
    "in_proj_weight": "attn.in_proj",
    "out_proj.weight": "attn.out_proj",
    "c_fc.weight": "mlp.c_fc",
    "c_proj.weight": "mlp.c_proj",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", default="cores.png")
    p.add_argument("--title", default=None)
    p.add_argument("--quantile", type=float, default=0.995,
                   help="robust symmetric colour limit; 1.0 uses the true max")
    p.add_argument("--blocks", default="0,1,2,5,6,7,9,10,11",
                   help="which transformer blocks to draw, comma separated, or 'all'. The default "
                        "samples the start, middle and end of the stack, which is what a "
                        "depth-wise trend needs and is far more legible than all twelve.")
    p.add_argument("--dpi", type=int, default=140)
    p.add_argument("--panel", type=float, default=1.35, help="inches per panel")
    return p.parse_args()


def organise(
    cores: dict[str, torch.Tensor], wanted: set[int] | None
) -> tuple[list[tuple[int, list[str | None]]], list[str]]:
    """Blocks down, tensor kind across, so a depth-wise trend is readable as a column."""

    blocks: dict[int, dict[str, str]] = {}
    extras: list[str] = []
    for name in cores:
        match = re.search(r"resblocks\.(\d+)\.", name)
        kind = next((k for k in BLOCK_KINDS if name.endswith(k)), None)
        if match is None or kind is None:
            extras.append(name)
            continue
        blocks.setdefault(int(match.group(1)), {})[kind] = name
    keep = sorted(blocks if wanted is None else (b for b in blocks if b in wanted))
    rows = [(i, [blocks[i].get(k) for k in BLOCK_KINDS]) for i in keep]
    return rows, sorted(extras)


def main() -> None:
    args = parse_args()
    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    payload = blob.get("subspace_parameterization") if isinstance(blob, dict) else None
    if payload is None:
        raise SystemExit(
            f"{args.ckpt} has no subspace_parameterization; that run was trained without "
            f"output.save_subspace_cores: true."
        )
    cores = {k: v.float() for k, v in payload["cores"].items()}

    stacked = torch.cat([c.flatten() for c in cores.values()]).abs()
    limit = max(float(torch.quantile(stacked, args.quantile)) if args.quantile < 1.0
                else float(stacked.max()), 1e-30)

    wanted = None if args.blocks.strip().lower() == "all" else {
        int(b) for b in args.blocks.split(",") if b.strip()
    }
    rows, extras = organise(cores, wanted)
    # The colour limit comes from every core, not only the drawn ones, so two
    # figures over different block selections stay on the same scale.
    n_rows = len(rows) + (1 if extras else 0)
    n_cols = max(len(BLOCK_KINDS), len(extras) or 1)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(args.panel * n_cols + 1.1, args.panel * n_rows + 0.5),
                             squeeze=False, constrained_layout=True)

    mesh = None
    for r in range(n_rows):
        for c in range(n_cols):
            ax = axes[r][c]
            ax.set_xticks([])
            ax.set_yticks([])
            if r < len(rows) and c < len(BLOCK_KINDS):
                name, label = rows[r][1][c], (KIND_LABEL[BLOCK_KINDS[c]] if r == 0 else None)
            elif r == len(rows) and c < len(extras):
                name, label = extras[c], extras[c].split(".")[-1]
            else:
                name, label = None, None
            if name is None:
                ax.set_axis_off()
                continue
            mesh = ax.imshow(cores[name].numpy(), cmap="RdBu_r", vmin=-limit, vmax=limit,
                             interpolation="nearest", aspect="equal")
            for spine in ax.spines.values():
                spine.set_edgecolor("#d0d0d0")
            if label:
                ax.set_title(label, fontsize=8, pad=3)
            if c == 0 and r < len(rows):
                ax.set_ylabel(f"blk {rows[r][0]}", fontsize=8)
            ax.text(0.96, 0.04, f"{float(cores[name].norm()):.2g}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=5.5, color="#333",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.7))

    bar = fig.colorbar(mesh, ax=axes, shrink=0.45, pad=0.01)
    bar.set_label("C[i, j]   (blue < 0 < red)", fontsize=8)
    bar.ax.tick_params(labelsize=7)
    k = cores[next(iter(cores))].shape[-1]
    drawn = sum(1 for _, row in rows for n in row if n) + len(extras)
    fig.suptitle(args.title or f"{Path(args.ckpt).parent.name}: {drawn} of {len(cores)} cores, "
                               f"k={k}, indices ordered by descending eigenvalue", fontsize=10)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    print(f"wrote {out}  ({out.stat().st_size/1e3:.0f} kB, colour limit +/-{limit:.3g})")
    print("corner number on each panel is ||C||_F")


if __name__ == "__main__":
    main()
