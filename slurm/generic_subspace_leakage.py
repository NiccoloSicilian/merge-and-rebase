"""How much of a task vector lives in the directions the pretrained model already uses.

The subspace method keeps, per matrix, the directions the task wants *relative to* the ones a
generic reference set already drives -- the top-k of ``A_task v = lambda (A_ref + ridge) v``. This
script measures the complementary quantity directly: given ``U_g`` and ``V_g``, the top-k directions
of the reference statistics *alone* (the generic ones the method is built to avoid), what fraction
of a task vector's energy sits inside them?

    rho(Delta) = || U_g^T Delta V_g ||_F^2  /  || Delta ||_F^2

One number per matrix, aggregated over the visual tower, computed twice: once for a standard
fine-tuning task vector and once for the method's. The claim the method makes is that its rho is the
lower of the two.

``U_g`` and ``V_g`` are the plain eigenvectors of the reference Grams, NOT the generalized
eigenvectors the strategy trains in:

    V_g = top-k eigenvectors of  A_ref = E[G^T G]   (input / column side)
    U_g = top-k eigenvectors of  S_ref = E[G G^T]   (output / row side)

Both arms are scored against *the same* ``U_g``/``V_g``, built once and cached, which is the only
way the comparison means anything.

Read rho against the chance column, never against zero. A random k-dimensional subspace of an
n-dimensional space already captures k/n of an isotropic vector's energy, so a two-sided rho has a
floor of roughly (k_rows/rows) * (k_cols/cols) -- at k=128 on a 768x768 matrix that is 0.028, and
a rho of 0.03 means "indistinguishable from chance", not "almost nothing". The ``--random-control``
arm measures that floor empirically under the same rank clamping.

Example::

    python scripts/generic_subspace_leakage.py \\
      --baseline-root src/checkpoints/ftall_vitb32_8vision   --baseline-stem full_last_ep.pt \\
      --method-root   src/checkpoints/subspace_vitb32_8vision_k128_ref300 \\
      --method-stem   subspace_last_ep.pt \\
      --k 128 --reference ImageNet1KWds --reference-batches 300 \\
      --out artifacts/generic_leakage.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from merge_and_rebase.data.templates import get_templates
from merge_and_rebase.data.vision_loaders import _imagenet1k_classnames
from merge_and_rebase.finetune import subspace_bases as sb
from merge_and_rebase.finetune._vision_runtime import ImageEncoder, build_image_encoder
from merge_and_rebase.finetune.strategies.subspace import _reference_loader
from merge_and_rebase.models import OpenClipBuildConfig
from merge_and_rebase.models.parameter_subsets import _visual_local_name

VISION8 = ["Cars", "DTD", "EuroSAT", "GTSRB", "MNIST", "RESISC45", "SUN397", "SVHN"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline-root", required=True, help="checkpoint dir of the standard fine-tuning arm")
    p.add_argument("--baseline-stem", default="full_last_ep.pt")
    p.add_argument("--method-root", required=True, help="checkpoint dir of the subspace arm")
    p.add_argument("--method-stem", default="subspace_last_ep.pt")
    p.add_argument("--tasks", default=",".join(VISION8))
    p.add_argument("--clip-model", default="ViT-B-32")
    p.add_argument("--clip-pretrained", default="openai")
    p.add_argument("--k", type=int, default=128, help="directions per side; match the trained bases")
    p.add_argument("--reference", default="ImageNet1KWds", help="the generic reference dataset")
    p.add_argument("--reference-batches", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--gram-cache", default="src/checkpoints/generic_grams",
                   help="where the reference Grams are cached; the expensive half of this script")
    p.add_argument("--rebuild-grams", action="store_true")
    p.add_argument("--head", choices=["imagenet", "task"], default="imagenet",
                   help="output space the reference Jacobian is probed through (see head_classnames)")
    p.add_argument("--random-control", action="store_true", default=True,
                   help="also score a Gaussian task vector, to show the chance floor empirically")
    p.add_argument("--out", default="artifacts/generic_leakage.json")
    return p.parse_args()


def build_backbone(
    args: argparse.Namespace, *, device: torch.device
) -> tuple[ImageEncoder, OpenClipBuildConfig]:
    """The visual tower, with no zero-shot head.

    ``OpenClipClassifier.forward`` is decorated ``@torch.no_grad()``, so gradients cannot flow
    through it and ``accumulate_grams`` would see none; ``ImageEncoder`` is the grad-enabled wrapper
    the training path uses. No head is built here: it costs 80k text-tower passes and is needed only
    for the reference Jacobian, which is cached. ``prompt_templates`` is irrelevant to the visual
    weights, so anything resolvable does for the backbone.
    """

    cfg = OpenClipBuildConfig(
        loader="openclip",
        model_name=args.clip_model,
        pretrained=args.clip_pretrained,
        device=str(args.device),
        dtype="fp32",
        prompt_templates=get_templates("ImageNet1K"),
    )
    return build_image_encoder(build_cfg=cfg, device=device), cfg


def build_head(
    model: ImageEncoder, args: argparse.Namespace, tasks: list[str], *, cache_dir: str
) -> None:
    """Populate the zero-shot head the reference objective probes through.

    ``r^T f(x)`` needs an output, and there is none without a head. Cached on disk under
    ``cache_dir``: 1000 ImageNet classnames over 80 templates is 80k text encodings, which is minutes
    on a GPU and the better part of an hour on CPU -- and it is the same tensor every run.
    """

    classnames, template_task = head_classnames(args, tasks)
    print(f"reference head: {args.head} ({len(classnames)} classes, templates of {template_task})")
    cfg = OpenClipBuildConfig(
        loader="openclip",
        model_name=args.clip_model,
        pretrained=args.clip_pretrained,
        device=str(args.device),
        dtype="fp32",
        prompt_templates=get_templates(template_task),
    )
    model.clip_model.build_zeroshot_text_features(
        list(classnames), cfg, cache_dir=cache_dir, cache_tag=f"zs_text_{args.head}"
    )


def find_checkpoint(root: Path, stem: str, task: str, args: argparse.Namespace) -> Path:
    """Locate a task's checkpoint under ``root``.

    ``train_vision`` writes ``<out_dir>/<model_name>/<pretrained>/<task>/<stem>_<kind>.pt``
    (``_task_checkpoint_paths``), so the backbone segments sit between the root and the task. The
    canonical path is tried first and a recursive search backs it up, because a run whose
    ``output.out_dir`` already named the backbone nests differently.
    """

    wanted = stem if stem.endswith(".pt") else f"{stem}.pt"
    canonical = root / args.clip_model / args.clip_pretrained / task / wanted
    if canonical.exists():
        return canonical

    matches = sorted(c for c in root.rglob(wanted) if task in c.parts)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise FileNotFoundError(
            f"{task}: {len(matches)} files named {wanted} under {root}; narrow --{'baseline' if 'ftall' in str(root) else 'method'}-root. "
            f"Found: {[str(m) for m in matches[:5]]}"
        )

    available = sorted(str(c.relative_to(root)) for c in root.rglob("*.pt"))
    raise FileNotFoundError(
        f"no checkpoint for {task} under {root}.\n"
        f"  tried: {canonical}\n"
        f"  the root actually holds {len(available)} .pt files"
        + (f", e.g. {available[:8]}" if available else " (none at all)")
        + "\n  pass the right --*-stem (the filename, e.g. full_last_ep.pt or subspace_last_ep.pt)"
    )


def head_classnames(args: argparse.Namespace, tasks: list[str]) -> tuple[list[str], str]:
    """Which output space the reference Jacobian is probed through.

    ``imagenet`` (the default) keeps one generic subspace for every task, which is what a *general*
    reference subspace should mean. ``task`` reproduces the training run instead, where the
    reference Grams were taken through each task's own head and ``U_g`` is therefore task-dependent;
    use it when you want the bases the run was actually built against.
    """

    if args.head == "imagenet":
        return list(_imagenet1k_classnames()), "ImageNet1K"
    path = find_checkpoint(Path(args.baseline_root), args.baseline_stem, tasks[0], args)
    blob = torch.load(path, map_location="cpu", weights_only=False)
    names = blob.get("classnames") if isinstance(blob, dict) else None
    if not names:
        raise ValueError(f"{path} carries no classnames")
    return list(names), tasks[0]


def visual_matrices(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    """The same 50 tensors the strategy trains: 2-D parameters of the visual tower."""

    named = list(model.named_parameters())
    visual = {name for name, _ in named if _visual_local_name(name) is not None}
    return sb.eligible_matrices(named, visual)


def gram_cache_path(args: argparse.Namespace) -> Path:
    # Every knob that changes the Grams is in the name, so two settings can never share a file.
    # `head` belongs here: the reference objective probes the model's output, so a different head
    # is a different Jacobian and therefore a different U_g.
    stem = (
        f"grams_{args.clip_model}_{args.clip_pretrained}_{args.reference}"
        f"_{args.head}_b{args.reference_batches}_bs{args.batch_size}_s{args.seed}.pt"
    ).replace("/", "-")
    return Path(args.gram_cache) / stem


def bases_cache_path(args: argparse.Namespace) -> Path:
    return gram_cache_path(args).with_name(
        gram_cache_path(args).stem + f"_bases_k{args.k}.pt"
    )


def reference_grams(
    args: argparse.Namespace,
    *,
    tasks: list[str],
    model: ImageEncoder,
    build_cfg: OpenClipBuildConfig,
    matrices: list[tuple[str, nn.Parameter]],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """``A_ref = E[G^T G]`` and ``S_ref = E[G G^T]`` on the generic reference set.

    Label-free (``kind="reference"`` probes ``r^T f(x)`` with a fresh random ``r``), which is why the
    reference set needs no usable label space. Cached, because this is the only slow step and both
    arms must be scored against the identical bases.
    """

    path = gram_cache_path(args)
    if path.exists() and not args.rebuild_grams:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        missing = [name for name, _ in matrices if name not in blob["inputs"]]
        if missing:
            raise ValueError(f"{path} does not cover {missing[0]}; pass --rebuild-grams")
        print(f"reference Grams loaded from {path}")
        return (
            {k: v.to(device) for k, v in blob["inputs"].items()},
            {k: v.to(device) for k, v in blob["outputs"].items()},
        )

    build_head(model, args, tasks, cache_dir=args.gram_cache)

    for _, param in model.named_parameters():
        param.requires_grad_(False)
    for _, param in matrices:
        param.requires_grad_(True)

    print(f"reference gradients on {args.reference}: {args.reference_batches} batches")
    loader = _reference_loader(
        reference=args.reference,
        model=model,
        build_cfg=build_cfg,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_fraction=args.val_fraction,
        seed=args.seed,
        log=print,
    )
    generator = torch.Generator(device=device).manual_seed(args.seed + 1)
    inputs, outputs, _ = sb.accumulate_grams(
        model=model,
        matrices=matrices,
        loader=loader,
        batches=args.reference_batches,
        kind="reference",
        device=device,
        generator=generator,
        log=print,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "inputs": {k: v.detach().cpu() for k, v in inputs.items()},
            "outputs": {k: v.detach().cpu() for k, v in outputs.items()},
            "meta": {
                "clip_model": args.clip_model,
                "clip_pretrained": args.clip_pretrained,
                "reference": args.reference,
                "batches": args.reference_batches,
                "batch_size": args.batch_size,
                "seed": args.seed,
            },
        },
        path,
    )
    print(f"reference Grams saved to {path}")
    return inputs, outputs


def generic_bases(
    gram: dict[str, torch.Tensor], matrices: list[tuple[str, nn.Parameter]], k: int, side: str
) -> dict[str, torch.Tensor]:
    """Top-k eigenvectors of the reference Gram, per matrix.

    The plain symmetric eigenproblem, deliberately: these are the directions the pretrained model
    drives *generically*, which is the thing the method removes -- not the task-relative directions
    it keeps.
    """

    out: dict[str, torch.Tensor] = {}
    for name, param in matrices:
        size = int(param.shape[0] if side == "output" else param.shape[1])
        rank = min(k, size)
        Q = gram[name].double().cpu()
        Q = 0.5 * (Q + Q.T)
        values, vectors = torch.linalg.eigh(Q)
        order = torch.argsort(values, descending=True)
        out[name] = vectors[:, order[:rank]].float()
    return out


def leakage(
    delta: torch.Tensor, left: torch.Tensor, right: torch.Tensor
) -> tuple[float, float, float, float]:
    """``(energy, rho_both, rho_left, rho_right)`` for one matrix."""

    D = delta.double()
    U = left.double()
    V = right.double()
    energy = float(D.pow(2).sum())
    if energy <= 0.0:
        return 0.0, float("nan"), float("nan"), float("nan")
    both = float((U.T @ D @ V).pow(2).sum()) / energy
    only_left = float((U.T @ D).pow(2).sum()) / energy
    only_right = float((D @ V).pow(2).sum()) / energy
    return energy, both, only_left, only_right


def load_task_vector(
    root: Path,
    stem: str,
    task: str,
    base_sd: dict[str, torch.Tensor],
    matrices: list[tuple[str, nn.Parameter]],
    args: argparse.Namespace,
) -> dict[str, torch.Tensor]:
    """``Delta = W_ft - W_0`` per matrix, from a ``save_format: full`` checkpoint.

    The subspace strategy saves materialized weights, so a reparameterized run and a plain one are
    read exactly the same way here.
    """

    path = find_checkpoint(root, stem, task, args)
    blob = torch.load(path, map_location="cpu", weights_only=False)
    state = blob.get("state_dict", blob) if isinstance(blob, dict) else blob
    if not isinstance(state, dict):
        raise ValueError(f"{path} holds no state_dict")

    deltas: dict[str, torch.Tensor] = {}
    missing = [name for name, _ in matrices if name not in state]
    if missing:
        sample = sorted(state)[:5]
        raise KeyError(
            f"{path} has no tensor '{missing[0]}' ({len(missing)} of {len(matrices)} missing); "
            f"checkpoint and model disagree. The file's first keys are {sample}"
        )
    for name, _ in matrices:
        deltas[name] = state[name].float() - base_sd[name].float()
    return deltas


def score_arm(
    deltas: dict[str, torch.Tensor],
    left: dict[str, torch.Tensor],
    right: dict[str, torch.Tensor],
    matrices: list[tuple[str, nn.Parameter]],
) -> dict[str, Any]:
    """Per-matrix rho, plus the energy-weighted aggregate.

    Weighted by each matrix's share of the total task-vector energy, not averaged flat: an
    unweighted mean would let the 50x768 position embedding count as much as a 3072x768 MLP.
    """

    rows = []
    total_energy = 0.0
    weighted = {"both": 0.0, "left": 0.0, "right": 0.0}
    for name, _ in matrices:
        energy, both, only_left, only_right = leakage(deltas[name], left[name], right[name])
        rows.append({"matrix": name, "energy": energy, "rho_both": both,
                     "rho_left": only_left, "rho_right": only_right})
        if math.isfinite(both):
            total_energy += energy
            weighted["both"] += energy * both
            weighted["left"] += energy * only_left
            weighted["right"] += energy * only_right
    denom = max(total_energy, 1e-30)
    return {
        "per_matrix": rows,
        "total_energy": total_energy,
        "rho_both": weighted["both"] / denom,
        "rho_left": weighted["left"] / denom,
        "rho_right": weighted["right"] / denom,
    }


def chance_floor(
    left: dict[str, torch.Tensor],
    right: dict[str, torch.Tensor],
    matrices: list[tuple[str, nn.Parameter]],
) -> dict[str, float]:
    """``(k_rows/rows) * (k_cols/cols)`` averaged over matrices, flat.

    What an isotropic task vector would score. Flat rather than energy-weighted because a random
    Delta carries no energy profile to weight by.
    """

    both, lefts, rights = [], [], []
    for name, param in matrices:
        rows, columns = int(param.shape[0]), int(param.shape[1])
        fraction_left = left[name].shape[1] / rows
        fraction_right = right[name].shape[1] / columns
        both.append(fraction_left * fraction_right)
        lefts.append(fraction_left)
        rights.append(fraction_right)
    n = max(len(both), 1)
    return {"rho_both": sum(both) / n, "rho_left": sum(lefts) / n, "rho_right": sum(rights) / n}


def main() -> None:
    args = parse_args()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    device = torch.device(args.device)

    model, build_cfg = build_backbone(args, device=device)
    matrices = visual_matrices(model)
    print(f"{len(matrices)} eligible matrices, k={args.k}")

    base_sd = {name: param.detach().cpu().clone() for name, param in model.named_parameters()}

    bases_path = bases_cache_path(args)
    if bases_path.exists() and not args.rebuild_grams:
        blob = torch.load(bases_path, map_location="cpu", weights_only=False)
        U_g, V_g = blob["output"], blob["input"]
        print(f"generic bases loaded from {bases_path}")
    else:
        inputs, outputs = reference_grams(
            args, tasks=tasks, model=model, build_cfg=build_cfg, matrices=matrices, device=device
        )
        print("solving the generic bases (plain eigenproblem on the reference Grams)")
        V_g = generic_bases(inputs, matrices, args.k, side="input")
        U_g = generic_bases(outputs, matrices, args.k, side="output")
        bases_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"input": V_g, "output": U_g, "k": args.k}, bases_path)
        print(f"generic bases saved to {bases_path}")

    floor = chance_floor(U_g, V_g, matrices)
    results: dict[str, Any] = {
        "config": vars(args),
        "chance_floor": floor,
        "tasks": {},
    }

    arms = {
        "standard_ft": (Path(args.baseline_root), args.baseline_stem),
        "subspace": (Path(args.method_root), args.method_stem),
    }

    print()
    print(f"{'task':<12} {'arm':<14} {'rho_both':>10} {'rho_left':>10} {'rho_right':>10} {'||D||^2':>12}")
    print("-" * 74)
    for task in tasks:
        results["tasks"][task] = {}
        for arm, (root, stem) in arms.items():
            deltas = load_task_vector(root, stem, task, base_sd, matrices, args)
            scored = score_arm(deltas, U_g, V_g, matrices)
            results["tasks"][task][arm] = scored
            print(f"{task:<12} {arm:<14} {scored['rho_both']:>10.4f} {scored['rho_left']:>10.4f} "
                  f"{scored['rho_right']:>10.4f} {scored['total_energy']:>12.4g}")
        if args.random_control:
            generator = torch.Generator().manual_seed(args.seed + 7)
            random_deltas = {
                name: torch.randn(param.shape, generator=generator) for name, param in matrices
            }
            scored = score_arm(random_deltas, U_g, V_g, matrices)
            results["tasks"][task]["random_control"] = scored
            print(f"{'':<12} {'random ctrl':<14} {scored['rho_both']:>10.4f} {scored['rho_left']:>10.4f} "
                  f"{scored['rho_right']:>10.4f} {scored['total_energy']:>12.4g}")
        print("-" * 74)

    print(f"{'chance':<12} {'(analytic)':<14} {floor['rho_both']:>10.4f} {floor['rho_left']:>10.4f} "
          f"{floor['rho_right']:>10.4f}")

    print()
    for arm in ("standard_ft", "subspace"):
        values = [results["tasks"][t][arm]["rho_both"] for t in tasks]
        print(f"mean rho_both over {len(tasks)} tasks, {arm:<12}: {sum(values) / len(values):.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
