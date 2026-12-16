"""Weight disentanglement error, Ortiz-Jimenez et al., arXiv:2305.12827, Eq. (6).

A model is weight-disentangled when adding two task vectors leaves each one's behaviour on its own
data unchanged. The paper measures the discrepancy directly, for a pair of tasks, over a grid of
merging coefficients::

    xi(a1, a2) = sum_t  E_{x ~ mu_t} [ dist( f(x; th0 + a_t tau_t),  f(x; th0 + a1 tau1 + a2 tau2) ) ]

with ``dist(y1, y2) = 1(y1 != y2)``, the prediction error. Note what this does *not* involve:
labels. The reference is the single-task model's own prediction, not the ground truth, so a pair
that is wrong in the same way on both models contributes nothing. Lower is more disentangled.

The grid is the point. Task arithmetic works because a CLIP model is disentangled in a small
neighbourhood of th0 and stops being so beyond it, which is why the optimal alpha is usually below
one. Reporting xi at a single alpha throws away the shape that makes the claim.

Cost is kept to 2G + 2G^2 evaluation passes rather than 4G^2: the single-task predictions depend on
one coefficient each, so they are computed once per axis value and cached. Use --limit to subsample
the test sets; the metric is a mean over examples and converges quickly.

Example::

    python slurm/weight_disentanglement.py \\
      --ckpt-root src/checkpoints/subspace_vitb32_8vision_k128_ref300 --stem subspace_last_ep.pt \\
      --pairs EuroSAT-SVHN,DTD-SUN397 --grid=-3,3,0.25 --limit 2000 \\
      --out artifacts/wd_subspace.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from merge_and_rebase.data.templates import get_templates
from merge_and_rebase.data.vision_loaders import build_vision_loaders, load_hf_splits
from merge_and_rebase.eval.datasets.vision8_14_20 import _vision_spec
from merge_and_rebase.finetune._vision_runtime import ImageEncoder, build_image_encoder
from merge_and_rebase.models import OpenClipBuildConfig

VISION8 = ["Cars", "DTD", "EuroSAT", "GTSRB", "MNIST", "RESISC45", "SUN397", "SVHN"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt-root", required=True, help="checkpoint dir of the arm to measure")
    p.add_argument("--stem", default="full_last_ep.pt")
    # The three pairs Ortiz-Jimenez et al. report, so the default reproduces
    # their Figure 3 rather than a subset of it.
    p.add_argument("--pairs", default="EuroSAT-SVHN,DTD-SUN397,Cars-RESISC45",
                   help="comma-separated TaskA-TaskB pairs; 'all' for every pair of --tasks")
    p.add_argument("--tasks", default=",".join(VISION8), help="task pool for --pairs all")
    p.add_argument("--grid", default="-3,3,0.25",
                   help="min,max,step for both alpha axes. Pass it as --grid=-3,3,0.25: "
                        "a leading minus makes argparse read the value as a flag otherwise.")
    p.add_argument("--limit", type=int, default=2000, help="test images per task; 0 = all")
    p.add_argument("--clip-model", default="ViT-B-32")
    p.add_argument("--clip-pretrained", default="openai")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--head-cache", default="src/checkpoints/zs_text_cache")
    # fp32 by default: fp16 storage perturbs normalised pixels by about 1e-3,
    # which is small but can flip a borderline argmax, and xi counts exactly
    # those flips. Use fp16 only when the tensor does not otherwise fit.
    p.add_argument("--image-dtype", default="fp32", choices=["fp16", "fp32"],
                   help="storage dtype for the resident image tensor; fp16 halves it, the forward "
                        "still runs in fp32")
    p.add_argument("--image-store", default="auto", choices=["auto", "cuda", "cpu"],
                   help="where the resident images live; auto tries the device and falls back")
    # TF32 keeps fp32 range with a 10-bit mantissa on the matmul inputs, which
    # is 2-4x on Ampere and later. The metric counts argmax flips, and a logit
    # gap narrow enough to be decided by mantissa bits 11-23 is already noise;
    # set "highest" if a run has to be bit-reproducible against an older one.
    p.add_argument("--matmul-precision", default="high", choices=["highest", "high", "medium"],
                   help="torch float32 matmul precision; 'high' enables TF32")
    p.add_argument("--out", default="artifacts/weight_disentanglement.json")
    return p.parse_args()


def build_cfg_for(args: argparse.Namespace, task: str) -> OpenClipBuildConfig:
    return OpenClipBuildConfig(
        loader="openclip",
        model_name=args.clip_model,
        pretrained=args.clip_pretrained,
        device=str(args.device),
        dtype="fp32",
        prompt_templates=get_templates(task),
    )


def find_checkpoint(root: Path, stem: str, task: str, args: argparse.Namespace) -> Path:
    """``train_vision`` writes <out_dir>/<model>/<pretrained>/<task>/<stem>."""

    wanted = stem if stem.endswith(".pt") else f"{stem}.pt"
    canonical = root / args.clip_model / args.clip_pretrained / task / wanted
    if canonical.exists():
        return canonical
    matches = sorted(c for c in root.rglob(wanted) if task in c.parts)
    if len(matches) == 1:
        return matches[0]
    available = sorted(str(c.relative_to(root)) for c in root.rglob("*.pt"))
    raise FileNotFoundError(
        f"no checkpoint for {task} under {root}; tried {canonical}. "
        f"The root holds {len(available)} .pt files" + (f", e.g. {available[:6]}" if available else "")
    )


def task_vector(
    path: Path, base_sd: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    """``tau = theta_ft - theta_0`` over the keys the checkpoint and the model share, on ``device``."""

    blob = torch.load(path, map_location="cpu", weights_only=False)
    state = blob.get("state_dict", blob) if isinstance(blob, dict) else blob
    if not isinstance(state, dict):
        raise ValueError(f"{path} holds no state_dict")
    shared = [k for k in base_sd if k in state]
    if not shared:
        raise KeyError(f"{path} shares no tensor names with the model; first model keys {sorted(base_sd)[:4]}")
    out = {}
    for k in shared:
        delta = state[k].float().to(device) - base_sd[k].float()
        if delta.any():
            out[k] = delta
    return out


@torch.no_grad()
def set_weights(
    targets: dict[str, torch.Tensor],
    base_sd: dict[str, torch.Tensor],
    deltas: list[tuple[float, dict[str, torch.Tensor]]],
) -> None:
    """theta <- theta_0 + sum_i coeff_i * tau_i, in place.

    Every tensor here already sits on the compute device, so this is device-local arithmetic with no
    host transfer. That matters more than it looks: this runs once per grid point, and with the base
    and the task vectors on the host it was a full CPU reconstruction of 88M parameters plus a
    350 MB upload per point -- several times the cost of the forward passes it exists to set up.
    """

    for name, target in targets.items():
        base = base_sd.get(name)
        if base is None:
            continue
        target.copy_(base)
        for coeff, tau in deltas:
            if coeff != 0.0 and name in tau:
                target.add_(tau[name], alpha=coeff)


@torch.no_grad()
def materialize(loader, device: torch.device, store_dtype: torch.dtype) -> torch.Tensor:
    """Decode and preprocess the whole split once, into a single resident tensor.

    This is the difference between a job that finishes and one that does not. The grid visits the
    same images G^2 times, and a DataLoader re-decodes and re-resizes every JPEG on each pass: at a
    25x25 grid that is 2.5M decodes per pair, which dwarfs the forward passes they feed. Held on the
    device when it fits -- 2000 images at 224x224 is 1.2 GB in fp32, 0.6 GB in fp16 -- so each grid
    point becomes pure matmul with no host involvement at all.
    """

    chunks = [batch[0].to(device=device, dtype=store_dtype, non_blocking=True) for batch in loader]
    if not chunks:
        raise ValueError("the loader yielded no batches")
    return torch.cat(chunks)


@torch.no_grad()
def predictions(model: ImageEncoder, images: torch.Tensor, batch_size: int) -> torch.Tensor:
    model.eval()
    out = []
    for start in range(0, images.shape[0], batch_size):
        batch = images[start:start + batch_size].float()
        out.append(model(batch).argmax(dim=-1).cpu())
    return torch.cat(out)


def build_test_loader(args: argparse.Namespace, task: str, preprocess) -> Any:
    hf_path, hf_config, split_map = _vision_spec(task)
    splits = load_hf_splits(hf_path, config=hf_config, requested_splits=list(set(split_map.values())))
    loaders = build_vision_loaders(
        splits,
        hf_path,
        preprocess=preprocess,
        ft_epochs=1,
        split_map=split_map,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_fraction=args.val_fraction,
        seed=args.seed,
        shuffle_train=False,
    )
    if args.limit and args.limit > 0:
        # A fixed random subset, not a prefix: several mirrors store their test
        # split in class order, where a prefix would cover a handful of classes.
        dataset = loaders.test.dataset
        generator = torch.Generator().manual_seed(args.seed)
        count = min(args.limit, len(dataset))
        index = torch.randperm(len(dataset), generator=generator)[:count].tolist()
        subset = torch.utils.data.Subset(dataset, index)
        loader = torch.utils.data.DataLoader(
            subset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
        )
        return loader, loaders.classnames
    return loaders.test, loaders.classnames


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    root = Path(args.ckpt_root)
    torch.set_float32_matmul_precision(args.matmul_precision)
    torch.backends.cudnn.benchmark = True
    print(f"matmul precision: {args.matmul_precision}")

    pool = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if args.pairs.strip().lower() == "all":
        pairs = [(a, b) for i, a in enumerate(pool) for b in pool[i + 1:]]
    else:
        pairs = []
        for item in args.pairs.split(","):
            a, _, b = item.strip().partition("-")
            if not a or not b:
                raise ValueError(f"bad pair '{item}'; expected TaskA-TaskB")
            pairs.append((a, b))

    lo, hi, step = (float(v) for v in args.grid.split(","))
    grid = np.round(np.arange(lo, hi + step / 2, step), 6)
    print(f"grid: {len(grid)} points per axis, {grid[0]} .. {grid[-1]} step {step}")

    model = build_image_encoder(build_cfg=build_cfg_for(args, pool[0]), device=device)
    # On the device, not the host: see set_weights.
    base_sd = {k: v.detach().clone().to(device) for k, v in model.state_dict().items()}
    targets = {**dict(model.named_parameters()), **dict(model.named_buffers())}

    results: dict[str, Any] = {"config": vars(args), "grid": grid.tolist(), "pairs": {}}

    for task_a, task_b in pairs:
        print(f"\n=== {task_a} - {task_b} ===")
        taus = [
            task_vector(find_checkpoint(root, args.stem, t, args), base_sd, device)
            for t in (task_a, task_b)
        ]
        print(f"  task vectors: {[len(t) for t in taus]} non-zero tensors each")

        store_dtype = torch.float16 if args.image_dtype == "fp16" else torch.float32
        images, heads = [], []
        for task in (task_a, task_b):
            cfg = build_cfg_for(args, task)
            loader, classnames = build_test_loader(args, task, model.clip_model.preprocess)
            where = device if args.image_store in ("auto", "cuda") else torch.device("cpu")
            try:
                resident = materialize(loader, where, store_dtype)
            except torch.cuda.OutOfMemoryError:
                if args.image_store == "cuda":
                    raise
                torch.cuda.empty_cache()
                print(f"  {task}: images do not fit on the device, keeping them on the host")
                resident = materialize(loader, torch.device("cpu"), store_dtype)
            size_gb = resident.numel() * resident.element_size() / 1e9
            print(f"  {task}: {resident.shape[0]} images resident on {resident.device} "
                  f"({size_gb:.2f} GB, {args.image_dtype})")
            # The head is the frozen text tower, so it does not move with alpha:
            # build it once per task and reuse it across the whole grid.
            model.clip_model.build_zeroshot_text_features(
                list(classnames), cfg, cache_dir=args.head_cache, cache_tag=f"zs_{task}"
            )
            heads.append(model.clip_model._zs_text_features.detach().clone())
            images.append(resident)

        # f(x; th0 + a_t tau_t) on task t's data: one coefficient each, so G passes not G^2.
        solo: list[dict[float, torch.Tensor]] = [{}, {}]
        for axis in (0, 1):
            for alpha in grid:
                set_weights(targets, base_sd, [(float(alpha), taus[axis])])
                model.clip_model._zs_text_features = heads[axis].to(device)
                solo[axis][float(alpha)] = predictions(model, images[axis], args.batch_size)
            print(f"  single-task predictions cached for axis {axis}")

        xi = np.zeros((len(grid), len(grid)), dtype=np.float64)
        for i, a1 in enumerate(grid):
            for j, a2 in enumerate(grid):
                set_weights(targets, base_sd, [(float(a1), taus[0]), (float(a2), taus[1])])
                total = 0.0
                for axis, alpha in ((0, a1), (1, a2)):
                    model.clip_model._zs_text_features = heads[axis].to(device)
                    merged = predictions(model, images[axis], args.batch_size)
                    total += float((merged != solo[axis][float(alpha)]).float().mean())
                xi[i, j] = total
            print(f"  row {i + 1}/{len(grid)}  a1={a1:+.2f}  min xi={xi[i].min():.4f}")

        del taus, images
        if device.type == "cuda":
            torch.cuda.empty_cache()

        best = np.unravel_index(int(np.argmin(xi)), xi.shape)
        in_box = (np.abs(grid) <= 1.0)
        results["pairs"][f"{task_a}-{task_b}"] = {
            "xi": xi.tolist(),
            "mean": float(xi.mean()),
            "mean_in_unit_box": float(xi[np.ix_(in_box, in_box)].mean()),
            "min": float(xi.min()),
            "argmin": [float(grid[best[0]]), float(grid[best[1]])],
        }
        print(f"  mean xi {xi.mean():.4f} | mean over [-1,1]^2 {xi[np.ix_(in_box, in_box)].mean():.4f} "
              f"| min {xi.min():.4f} at ({grid[best[0]]:+.2f}, {grid[best[1]]:+.2f})")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
