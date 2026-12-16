"""Heatmaps of the weight disentanglement error, one row per arm, one column per task pair.

Reads the JSON that ``weight_disentanglement.py`` writes. Following Ortiz-Jimenez et al.
(arXiv:2305.12827, Fig. 3): light regions are where disentanglement is stronger, and a box marks the
alpha search space actually used for merging.

The encoding is sequential magnitude, so it is one hue, light to dark -- never a rainbow, which
would invent category boundaries at the colour transitions and mislead about where the error
actually jumps. All panels share one colour scale, because the comparison between arms is the whole
point and per-panel scales would hide it.

Example::

    python slurm/plot_disentanglement.py \\
      artifacts/wd_ft.json:"Full fine-tuning" \\
      artifacts/wd_subspace.json:"Subspace" \\
      --out artifacts/disentanglement.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", help="path.json or path.json:Label, one per arm")
    p.add_argument("--out", default="artifacts/disentanglement.png")
    p.add_argument("--box", type=float, default=1.0, help="half-width of the search-space box; 0 to omit")
    p.add_argument("--vmax", type=float, default=None, help="shared colour ceiling; default is the data max")
    p.add_argument("--dpi", type=int, default=200)
    return p.parse_args()


def load(spec: str) -> tuple[str, dict]:
    path, _, label = spec.partition(":")
    blob = json.loads(Path(path).read_text())
    return (label or Path(path).stem), blob


def main() -> None:
    args = parse_args()
    arms = [load(spec) for spec in args.inputs]

    pair_names: list[str] = []
    for _, blob in arms:
        for name in blob["pairs"]:
            if name not in pair_names:
                pair_names.append(name)
    if not pair_names:
        raise SystemExit("no pairs found in the inputs")

    # One scale for every panel: the arms are being compared, so a per-panel
    # scale would make the better one look identical to the worse one.
    vmax = args.vmax or max(
        float(np.max(blob["pairs"][n]["xi"])) for _, blob in arms for n in blob["pairs"]
    )

    rows, cols = len(arms), len(pair_names)
    fig, axes = plt.subplots(
        rows, cols, figsize=(3.1 * cols + 1.2, 3.0 * rows), squeeze=False, constrained_layout=True
    )

    mesh = None
    for r, (label, blob) in enumerate(arms):
        grid = np.asarray(blob["grid"], dtype=float)
        extent = [grid[0], grid[-1], grid[0], grid[-1]]
        for c, name in enumerate(pair_names):
            ax = axes[r][c]
            entry = blob["pairs"].get(name)
            if entry is None:
                ax.set_axis_off()
                continue
            # xi[i, j] is alpha1 = grid[i], alpha2 = grid[j]; imshow puts the
            # first axis vertical, so alpha1 is y and origin must be lower.
            mesh = ax.imshow(
                np.asarray(entry["xi"], dtype=float),
                origin="lower", extent=extent, vmin=0.0, vmax=vmax,
                cmap="cividis_r", interpolation="nearest", aspect="equal",
            )
            if args.box > 0:
                ax.add_patch(
                    plt.Rectangle(
                        (-args.box, -args.box), 2 * args.box, 2 * args.box,
                        fill=False, edgecolor="#c0392b", linewidth=1.6,
                    )
                )
            ax.axhline(0.0, color="#4a4a4a", linewidth=0.6, alpha=0.5)
            ax.axvline(0.0, color="#4a4a4a", linewidth=0.6, alpha=0.5)
            if r == 0:
                ax.set_title(name.replace("-", " – "), fontsize=11)
            if c == 0:
                ax.set_ylabel(f"{label}\n" + r"$\alpha_1$", fontsize=10)
            else:
                ax.set_yticklabels([])
            if r == rows - 1:
                ax.set_xlabel(r"$\alpha_2$", fontsize=10)
            else:
                ax.set_xticklabels([])
            ax.tick_params(labelsize=8, length=2, color="#9a9a9a")
            for spine in ax.spines.values():
                spine.set_edgecolor("#cccccc")
            inside = float(entry.get("mean_in_unit_box", float("nan")))
            ax.text(
                0.03, 0.97, f"$\\bar\\xi_{{[-1,1]^2}}$ = {inside:.3f}",
                transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
                color="#1a1a1a",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#dddddd", alpha=0.85),
            )

    bar = fig.colorbar(mesh, ax=axes, shrink=0.85, pad=0.015)
    bar.set_label(r"disentanglement error  $\xi(\alpha_1,\alpha_2)$     (lighter = better)", fontsize=9)
    bar.ax.tick_params(labelsize=8)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    print(f"wrote {out}  ({rows} arm(s) x {cols} pair(s), shared scale 0..{vmax:.3f})")
    pdf = out.with_suffix(".pdf")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    print(f"wrote {pdf}")


if __name__ == "__main__":
    main()
