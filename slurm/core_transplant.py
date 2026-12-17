"""Does a subspace core carry task content independently of the basis it was fitted in?

The method writes each expert's update as ``Delta = U C V^T``: ``U`` and ``V`` are frozen bases read
off gradient statistics at theta_0, and ``C`` is the only thing training touches. That split invites
a question the method itself does not answer -- is ``C`` the *task*, expressed in whatever
coordinates the basis happens to provide, or is it only meaningful against the exact ``U``/``V`` it
was fitted against?

ViT-B/32 and ViT-B/16 make the question answerable. They share width (768) and depth (12) and differ
only in patch size, so every transformer matrix has identical shape in both and a ``k x k`` core
transplants without reshaping. This script takes ``U``/``V`` from a B/32 run and ``C`` from a B/16
run on the same task, builds ``theta_0^{B/32} + U C_{B/16} V^T``, and evaluates it.

Four arms, because the transplant number means nothing alone:

  zero_shot   theta_0, the floor
  native      B/32's own C, the expert -- the ceiling this is measured against
  transplant  B/16's C in B/32's basis, the question
  random      a Gaussian C matched to the transplant's Frobenius norm per matrix

The last one is the control that decides the result. If ``transplant`` beats ``random`` the core
carries transferable task content; if they land together, the subspace is simply a place where
perturbations of that size do no harm, and the transplant proved nothing.

Example::

    python slurm/core_transplant.py --task GTSRB \\
      --basis-root  src/checkpoints/subspace_vitb32_8vision_k128_ref300 \\
      --core-root   src/checkpoints/subspace_vitb16_8vision_k128_ref300 \\
      --core-clip-model ViT-B-16 \\
      --out artifacts/transplant_GTSRB.json
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any

import torch

from merge_and_rebase.data.templates import get_templates
from merge_and_rebase.data.vision_loaders import build_vision_loaders, load_hf_splits
from merge_and_rebase.eval.datasets.vision8_14_20 import _vision_spec
from merge_and_rebase.finetune import subspace_bases as sb
from merge_and_rebase.finetune._vision_runtime import build_image_encoder
from merge_and_rebase.models import OpenClipBuildConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True)
    p.add_argument("--basis-root", required=True, help="run that supplies U and V (and theta_0's backbone)")
    p.add_argument("--core-root", required=True, help="run that supplies C")
    p.add_argument("--basis-clip-model", default="ViT-B-32")
    p.add_argument("--core-clip-model", default="ViT-B-16")
    p.add_argument("--clip-pretrained", default="openai")
    p.add_argument("--stem", default="subspace_last_ep.pt")
    # A core fitted against one backbone's gradient scale has no reason to
    # arrive at the right magnitude in another's, so the transplant is swept
    # rather than evaluated at 1.0 and declared dead. The native arm is swept on
    # the same grid: if the transplant's optimum sits elsewhere, that is a
    # statement about scale, and only a shared grid can show it.
    p.add_argument("--alphas", default="0.25,0.5,0.75,1.0,1.25,1.5,2.0",
                   help="comma-separated scales applied to the delta arms")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--head-cache", default="src/checkpoints/zs_text_cache")
    p.add_argument("--matmul-precision", default="high", choices=["highest", "high", "medium"])
    p.add_argument("--align", default="both", choices=["basis", "activation", "both"],
                   help="fit the rotations on the bases, on the core activations, or report both")
    p.add_argument("--align-samples", type=int, default=512,
                   help="images used to fit the activation alignment (CLS row only)")
    p.add_argument("--out", default=None)
    return p.parse_args()


def find_checkpoint(root: Path, stem: str, task: str, clip_model: str, pretrained: str) -> Path:
    canonical = root / clip_model / pretrained / task / stem
    if canonical.exists():
        return canonical
    matches = sorted(c for c in root.rglob(stem) if task in c.parts)
    if len(matches) == 1:
        return matches[0]
    available = sorted(str(c.relative_to(root)) for c in root.rglob("*.pt"))
    raise FileNotFoundError(
        f"no checkpoint for {task} under {root}; tried {canonical}. "
        f"The root holds {len(available)} .pt files" + (f", e.g. {available[:6]}" if available else "")
    )


def load_payload(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any] | None]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    state = blob.get("state_dict", blob) if isinstance(blob, dict) else blob
    if not isinstance(state, dict):
        raise ValueError(f"{path} holds no state_dict")
    return state, (blob.get("subspace_parameterization") if isinstance(blob, dict) else None)


def bases_from_cache(root: Path, task: str, k_hint: str = "*") -> dict[str, dict[str, torch.Tensor]]:
    """``U``/``V`` as written by ``save_cached``, for a run that predates ``save_subspace_cores``."""

    pattern = str(root / "subspace_bases" / f"subspace_{task}_k{k_hint}_*.pt")
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"no basis cache for {task} under {root / 'subspace_bases'}. Either the run used a "
            f"different cache_dir, or re-run it with output.save_subspace_cores: true."
        )
    if len(matches) > 1:
        raise FileNotFoundError(
            f"{len(matches)} basis caches match {pattern}; they differ in k, delta or seed. "
            f"Pass the one you mean by narrowing --basis-root. Found: {[Path(m).name for m in matches]}"
        )
    blob = torch.load(matches[0], map_location="cpu", weights_only=False)
    print(f"bases from cache: {Path(matches[0]).name}")
    return blob["bases"]


def resolve_bases(
    root: Path, task: str, payload: dict[str, Any] | None
) -> dict[str, dict[str, torch.Tensor | None]]:
    """Prefer the checkpoint's own bases; fall back to the cache the run wrote."""

    if payload is not None:
        print("bases from the checkpoint's subspace_parameterization")
        return {
            name: {"basis": payload["input_bases"][name],
                   "output_basis": payload["output_bases"].get(name)}
            for name in payload["input_bases"]
        }
    return bases_from_cache(root, task)


def cores_from(payload: dict[str, Any] | None, path: Path) -> dict[str, torch.Tensor]:
    if payload is None:
        raise ValueError(
            f"{path} carries no subspace_parameterization. Re-run that arm with "
            f"output.save_subspace_cores: true -- C cannot be recovered without its own bases."
        )
    return payload["cores"]


def native_cores(
    state: dict[str, torch.Tensor],
    base_sd: dict[str, torch.Tensor],
    bases: dict[str, dict[str, torch.Tensor | None]],
) -> dict[str, torch.Tensor]:
    """``C = U^T Delta V``, exact because the bases are orthonormal."""

    out = {}
    for name, entry in bases.items():
        if name not in state or name not in base_sd:
            continue
        delta = state[name].float() - base_sd[name].float()
        V = entry["basis"].float()
        U = entry["output_basis"]
        out[name] = (U.float().T @ delta @ V) if U is not None else (delta @ V)
    return out


def delta_from(
    cores: dict[str, torch.Tensor], bases: dict[str, dict[str, torch.Tensor | None]]
) -> tuple[dict[str, torch.Tensor], list[str]]:
    """``U C V^T`` where the shapes agree, and the names where they do not."""

    deltas, skipped = {}, []
    for name, entry in bases.items():
        core = cores.get(name)
        if core is None:
            skipped.append(f"{name} (no core)")
            continue
        V = entry["basis"].float()
        U = entry["output_basis"]
        U = None if U is None else U.float()
        expected = (U.shape[1] if U is not None else V.shape[1], V.shape[1])
        if tuple(core.shape) != expected:
            # The honest failure: B/32's positional_embedding is 50x768 and
            # B/16's is 197x768, so rank_for clamps them to different k.
            skipped.append(f"{name} (core {tuple(core.shape)} vs basis {expected})")
            continue
        deltas[name] = (U @ core.float() @ V.T) if U is not None else (core.float() @ V.T)
    return deltas, skipped


def procrustes(target: torch.Tensor, source: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    """``Q`` minimising ``|| target Q - source ||_F`` over orthogonal ``Q``, with its residual.

    ``top_directions`` ends in a QR, so a basis is *an* orthonormal basis of the span and not a
    canonical one: the same subspace, solved twice, comes back rotated. ``C[i, j]`` therefore names
    "direction i of U_s against direction j of V_s", and dropping it into another run's basis
    silently reinterprets those indices. Aligning first removes that nuisance, leaving the question
    of whether the core carries content rather than whether two QRs happened to agree.

    The solution is the usual one: with ``target^T source = W S Z^T``, ``Q = W Z^T``. The singular
    values are the cosines of the principal angles between the two spans, so their mean reports how
    much of an alignment was available -- near 1.0 the subspaces coincide, near ``sqrt(k/n)`` they
    are no closer than two random ones and no rotation can help.
    """

    overlap = (target.double().T @ source.double())
    W, S, Zh = torch.linalg.svd(overlap, full_matrices=False)
    Q = (W @ Zh).float()
    # ||A Q - B||_F^2 = ||A||^2 + ||B||^2 - 2 sum(S), for any A and B. The
    # orthonormal case collapses it to 2k - 2 sum(S), but activation matrices
    # are not orthonormal and that shortcut goes negative under the root.
    squared = (
        float(target.double().pow(2).sum())
        + float(source.double().pow(2).sum())
        - 2.0 * float(S.sum())
    )
    residual = float(max(squared, 0.0) ** 0.5)
    # A principal cosine only when the inputs are orthonormal bases; for
    # activations it is just the mean singular value of the cross-product.
    return Q, float(S.mean()), residual


@torch.no_grad()
def core_activations(
    model: Any,
    bases: dict[str, dict[str, torch.Tensor | None]],
    base_sd: dict[str, torch.Tensor],
    images: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> dict[str, dict[str, torch.Tensor]]:
    """What the data looks like in core coordinates: ``H V`` and ``H W_0^T U``.

    With ``Delta = U C V^T`` acting on a column ``x``, the core reads ``V^T x`` and writes
    ``C V^T x``; stacked as rows that is ``H V`` in and ``H V C^T`` out. Aligning on these rather
    than on the bases themselves asks which target direction *behaves* like source direction ``j``
    on the same inputs, instead of which one points the same way in ambient space -- and the bases
    are only defined up to a rotation, so the second question is partly about the eigensolver.

    The output side is computed as ``H W_0^T`` rather than hooked: ``in_proj``'s 2304-wide output is
    internal to the attention module and never appears at its boundary, while ``H`` is available for
    every matrix. Only the CLS row is kept, because B/16 and B/32 carry 197 and 50 tokens per image
    and nothing else puts the two models' rows in correspondence.
    """

    modules, _ = sb.input_modules(
        model, [(n, torch.empty(base_sd[n].shape)) for n in bases if n in base_sd],
        probe=lambda: model(images[:2].to(device)),
    )
    captured: dict[str, list[torch.Tensor]] = {name: [] for name in modules}
    handles = []

    def make(name: str):
        def hook(_module, args):
            if not args or not isinstance(args[0], torch.Tensor):
                return
            activations = args[0].detach()
            if activations.dim() == 3:
                activations = activations[:, 0, :]        # CLS
            captured[name].append(activations.reshape(-1, activations.shape[-1]).float().cpu())
        return hook

    for name, module in modules.items():
        handles.append(module.register_forward_pre_hook(make(name)))
    try:
        for start in range(0, images.shape[0], batch_size):
            model(images[start:start + batch_size].to(device, non_blocking=True))
    finally:
        for handle in handles:
            handle.remove()

    out: dict[str, dict[str, torch.Tensor]] = {}
    for name, chunks in captured.items():
        if not chunks:
            continue
        H = torch.cat(chunks)
        V = bases[name]["basis"].float().cpu()
        U = bases[name].get("output_basis")
        entry = {"in": H @ V}
        if U is not None:
            # Y = H W_0^T, the layer's own output, then into the output core basis.
            entry["out"] = (H @ base_sd[name].float().cpu().T) @ U.float().cpu()
        out[name] = entry
    return out


def canonical_correlations(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Mean canonical correlation: what *any* linear map could relate, bounding orthogonal Q."""

    Xc, Yc = X.double() - X.double().mean(0), Y.double() - Y.double().mean(0)
    Qx = torch.linalg.qr(Xc)[0]
    Qy = torch.linalg.qr(Yc)[0]
    return float(torch.linalg.svdvals(Qx.T @ Qy).clamp(0, 1).mean())


def align_cores_by_activation(
    cores: dict[str, torch.Tensor],
    source_acts: dict[str, dict[str, torch.Tensor]],
    target_acts: dict[str, dict[str, torch.Tensor]],
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, float]]]:
    """``C' = Q_u C Q_v^T`` with the rotations fitted on core activations, not on the bases."""

    aligned: dict[str, torch.Tensor] = {}
    report: dict[str, dict[str, float]] = {}
    for name, core in cores.items():
        src, dst = source_acts.get(name), target_acts.get(name)
        if src is None or dst is None:
            continue
        Q_v, _, _ = procrustes(dst["in"], src["in"])
        entry = {
            "residual_in": float((dst["in"] @ Q_v - src["in"]).norm() / src["in"].norm().clamp_min(1e-12)),
            "cca_in": canonical_correlations(dst["in"], src["in"]),
        }
        if "out" in src and "out" in dst:
            Q_u, _, _ = procrustes(dst["out"], src["out"])
            entry["residual_out"] = float(
                (dst["out"] @ Q_u - src["out"]).norm() / src["out"].norm().clamp_min(1e-12)
            )
            entry["cca_out"] = canonical_correlations(dst["out"], src["out"])
            aligned[name] = Q_u @ core.float() @ Q_v.T
        else:
            aligned[name] = core.float() @ Q_v.T
        report[name] = entry
    return aligned, report


def align_cores(
    cores: dict[str, torch.Tensor],
    source_bases: dict[str, dict[str, torch.Tensor | None]],
    target_bases: dict[str, dict[str, torch.Tensor | None]],
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, float]]]:
    """Rotate each core from its own basis into the target's: ``C' = Q_u C Q_v^T``."""

    aligned: dict[str, torch.Tensor] = {}
    report: dict[str, dict[str, float]] = {}
    for name, core in cores.items():
        src, dst = source_bases.get(name), target_bases.get(name)
        if src is None or dst is None:
            continue
        V_s, V_t = src["basis"].float(), dst["basis"].float()
        U_s, U_t = src.get("output_basis"), dst.get("output_basis")
        if V_s.shape != V_t.shape:
            continue
        Q_v, cos_v, res_v = procrustes(V_t, V_s)
        entry = {"cos_in": cos_v, "residual_in": res_v}
        if U_s is None or U_t is None:
            aligned[name] = core.float() @ Q_v.T
        else:
            U_s, U_t = U_s.float(), U_t.float()
            if U_s.shape != U_t.shape:
                continue
            Q_u, cos_u, res_u = procrustes(U_t, U_s)
            entry.update({"cos_out": cos_u, "residual_out": res_u})
            aligned[name] = Q_u @ core.float() @ Q_v.T
        report[name] = entry
    return aligned, report


@torch.no_grad()
def apply_delta(
    targets: dict[str, torch.Tensor],
    base_sd: dict[str, torch.Tensor],
    deltas: dict[str, torch.Tensor],
    scale: float,
) -> None:
    for name, target in targets.items():
        base = base_sd.get(name)
        if base is None:
            continue
        target.copy_(base)
        if scale != 0.0 and name in deltas:
            target.add_(deltas[name].to(target.device, target.dtype), alpha=scale)


def build_arena(
    args: argparse.Namespace, clip_model: str, device: torch.device
) -> tuple[Any, Any, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """A model, its loader and its zero-shot head, plus theta_0 and the writable tensors.

    Each backbone gets its own loader and its own head: the preprocessing is nominally the same
    224x224 for both, but the text towers are different models, so the zero-shot classifier has to
    be rebuilt rather than carried across.
    """

    cfg = OpenClipBuildConfig(
        loader="openclip", model_name=clip_model, pretrained=args.clip_pretrained,
        device=str(args.device), dtype="fp32", prompt_templates=get_templates(args.task),
    )
    model = build_image_encoder(build_cfg=cfg, device=device)
    hf_path, hf_config, split_map = _vision_spec(args.task)
    splits = load_hf_splits(hf_path, config=hf_config, requested_splits=list(set(split_map.values())))
    loaders = build_vision_loaders(
        splits, hf_path, preprocess=model.clip_model.preprocess, ft_epochs=1, split_map=split_map,
        batch_size=args.batch_size, num_workers=args.num_workers,
        val_fraction=args.val_fraction, seed=args.seed, shuffle_train=False,
    )
    model.clip_model.build_zeroshot_text_features(
        list(loaders.classnames), cfg, cache_dir=args.head_cache,
        cache_tag=f"zs_{clip_model}_{args.task}",
    )
    base_sd = {k: v.detach().clone().to(device) for k, v in model.state_dict().items()}
    targets = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    return model, loaders, base_sd, targets


@torch.no_grad()
def apply_state(
    targets: dict[str, torch.Tensor], base_sd: dict[str, torch.Tensor], state: dict[str, torch.Tensor]
) -> None:
    """Load a checkpoint's weights outright, for the arms that are not a delta."""

    for name, target in targets.items():
        source = state.get(name, base_sd.get(name))
        if source is not None:
            target.copy_(source.to(target.device, target.dtype))


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    torch.set_float32_matmul_precision(args.matmul_precision)

    basis_root, core_root = Path(args.basis_root), Path(args.core_root)
    basis_ckpt = find_checkpoint(basis_root, args.stem, args.task, args.basis_clip_model, args.clip_pretrained)
    core_ckpt = find_checkpoint(core_root, args.stem, args.task, args.core_clip_model, args.clip_pretrained)
    basis_state, basis_payload = load_payload(basis_ckpt)
    core_state, core_payload = load_payload(core_ckpt)

    results: dict[str, Any] = {"task": args.task, "config": vars(args), "arms": {}}
    rows: list[tuple[str, str, float, float]] = []

    # ---- source backbone: the model C was fitted on ----
    print(f"=== source {args.core_clip_model} ===")
    model, loaders, base_sd, targets = build_arena(args, args.core_clip_model, device)
    print(f"{args.task}: {loaders.sizes['test']} test images, {len(loaders.classnames)} classes")
    for arm, state in (("source_zero_shot", {}), ("source_finetuned", core_state)):
        apply_state(targets, base_sd, state)
        acc = float(model.top1(loaders.test, str(device)))
        norm = float(sum((state[k].float().cpu() - base_sd[k].float().cpu()).pow(2).sum()
                         for k in state if k in base_sd) ** 0.5) if state else 0.0
        rows.append((arm, args.core_clip_model, acc, norm))
        print(f"  {arm:<20}{acc:>9.4f}")

    source_acts = None
    shared_images = None
    if args.align in ("activation", "both"):
        # One fixed set of images, held so the target sees exactly the same ones.
        # Both backbones preprocess to 224x224, so a single tensor serves both.
        collected, total = [], 0
        for batch in loaders.test:
            collected.append(batch[0])
            total += batch[0].shape[0]
            if total >= args.align_samples:
                break
        shared_images = torch.cat(collected)[:args.align_samples]
        apply_state(targets, base_sd, {})      # theta_0: the bases were derived there
        source_bases_early = resolve_bases(core_root, args.task, core_payload)
        source_acts = core_activations(
            model, source_bases_early, base_sd, shared_images, device, args.batch_size
        )
        print(f"  source core activations on {shared_images.shape[0]} images, "
              f"{len(source_acts)} matrices")

    del model, loaders, base_sd, targets
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---- target backbone: the model the core is transplanted into ----
    print(f"\n=== target {args.basis_clip_model} ===")
    model, loaders, base_sd, targets = build_arena(args, args.basis_clip_model, device)
    base_cpu = {k: v.cpu() for k, v in base_sd.items()}

    bases = resolve_bases(basis_root, args.task, basis_payload)
    source_bases = resolve_bases(core_root, args.task, core_payload)
    foreign = cores_from(core_payload, core_ckpt)
    own = native_cores(basis_state, base_cpu, bases)
    print(f"{len(bases)} bases | {len(own)} native cores | {len(foreign)} foreign cores")

    native, _ = delta_from(own, bases)

    act_aligned: dict[str, torch.Tensor] = {}
    if source_acts is not None:
        apply_state(targets, base_sd, {})
        target_acts = core_activations(
            model, bases, base_sd, shared_images, device, args.batch_size
        )
        act_cores, act_report = align_cores_by_activation(foreign, source_acts, target_acts)
        act_aligned, _ = delta_from(act_cores, bases)
        if act_report:
            def mean(key: str) -> float:
                values = [v[key] for v in act_report.values() if key in v]
                return sum(values) / max(len(values), 1)

            print(f"activation alignment over {len(act_report)} matrices: "
                  f"residual in={mean('residual_in'):.4f} out={mean('residual_out'):.4f} | "
                  f"mean CCA in={mean('cca_in'):.4f} out={mean('cca_out'):.4f}")
            results["activation_alignment"] = {
                "matrices": len(act_report), "samples": int(shared_images.shape[0]),
                "mean_residual_in": mean("residual_in"), "mean_residual_out": mean("residual_out"),
                "mean_cca_in": mean("cca_in"), "mean_cca_out": mean("cca_out"),
                "per_matrix": act_report,
            }

    aligned_cores, alignment = align_cores(foreign, source_bases, bases)
    aligned, skipped = delta_from(aligned_cores, bases)
    if alignment:
        cos_in = sum(v["cos_in"] for v in alignment.values()) / len(alignment)
        outs = [v["cos_out"] for v in alignment.values() if "cos_out" in v]
        cos_out = sum(outs) / len(outs) if outs else float("nan")
        # sqrt(k/n) is where two independent subspaces of this size already sit,
        # so the alignment is only meaningful above it.
        print(f"procrustes over {len(alignment)} matrices: mean principal cosine "
              f"in={cos_in:.4f} out={cos_out:.4f}")
        results["alignment"] = {
            "matrices": len(alignment), "mean_cos_in": cos_in, "mean_cos_out": cos_out,
            "per_matrix": alignment,
        }
    if skipped:
        print(f"skipped {len(skipped)}: {'; '.join(skipped[:4])}{'...' if len(skipped) > 4 else ''}")
    print(f"transplanted {len(aligned)} matrices")

    # A Gaussian core matched per matrix to the transplant's Frobenius norm:
    # the same movement, in the same subspace, carrying no task.
    generator = torch.Generator().manual_seed(args.seed)
    matched = {}
    for name in aligned_cores:
        reference = aligned_cores[name].float()
        draw = torch.randn(reference.shape, generator=generator)
        matched[name] = draw * (reference.norm() / draw.norm().clamp_min(1e-12))
    random_delta, _ = delta_from(matched, bases)

    results["transplanted_matrices"] = len(aligned)
    results["skipped"] = skipped

    apply_state(targets, base_sd, {})
    rows.append(("target_zero_shot", args.basis_clip_model,
                 float(model.top1(loaders.test, str(device))), 0.0))
    print(f"  {'target_zero_shot':<20}{rows[-1][2]:>9.4f}")

    apply_state(targets, base_sd, basis_state)
    rows.append(("target_finetuned", args.basis_clip_model,
                 float(model.top1(loaders.test, str(device))), 0.0))
    print(f"  {'target_finetuned':<20}{rows[-1][2]:>9.4f}")

    alphas = sorted({float(a) for a in args.alphas.split(",")})
    sweep_arms = [("target_native", native)]
    if args.align in ("basis", "both"):
        sweep_arms.append(("target_transplant_basis", aligned))
    if args.align in ("activation", "both") and act_aligned:
        sweep_arms.append(("target_transplant_act", act_aligned))
    sweep_arms.append(("target_random", random_delta))
    sweep_arms = tuple(sweep_arms)
    sweeps: dict[str, dict[float, float]] = {}
    for arm, deltas in sweep_arms:
        base_norm = float(sum(d.double().pow(2).sum() for d in deltas.values()) ** 0.5)
        sweeps[arm] = {}
        for alpha in alphas:
            apply_delta(targets, base_sd, deltas, alpha)
            acc = float(model.top1(loaders.test, str(device)))
            sweeps[arm][alpha] = acc
            results["arms"].setdefault(arm, {"backbone": args.basis_clip_model, "sweep": {}})
            results["arms"][arm]["sweep"][f"{alpha:g}"] = {
                "top1": acc, "delta_norm": base_norm * abs(alpha)
            }
        best = max(sweeps[arm], key=lambda a: sweeps[arm][a])
        results["arms"][arm]["best_alpha"] = best
        results["arms"][arm]["best_top1"] = sweeps[arm][best]
        results["arms"][arm]["top1_at_1"] = sweeps[arm].get(1.0)
        rows.append((f"{arm} @ best a={best:g}", args.basis_clip_model,
                     sweeps[arm][best], base_norm * abs(best)))
        print(f"  {arm:<20} best {sweeps[arm][best]:.4f} at alpha={best:g}")

    apply_delta(targets, base_sd, {}, 0.0)

    print(f"\n{'alpha':<8}" + "".join(f"{a:<20}" for a, _ in sweep_arms))
    print("-" * (8 + 20 * len(sweep_arms)))
    for alpha in alphas:
        line = f"{alpha:<8.2f}"
        for arm, _ in sweep_arms:
            marker = " *" if alpha == results["arms"][arm]["best_alpha"] else "  "
            line += f"{sweeps[arm][alpha]:.4f}{marker}" + " " * 12
        print(line)
    print("                                                      * best on the grid")

    print(f"\n{'arm':<26}{'backbone':<12}{'top1':>9}{'||delta||_F':>14}")
    print("-" * 61)
    for arm, backbone, acc, norm in rows:
        print(f"{arm:<26}{backbone:<12}{acc:>9.4f}{norm:>14.3f}")
        if arm not in results["arms"]:
            results["arms"][arm] = {"backbone": backbone, "top1": acc, "delta_norm": norm}

    # target_native rebuilds the checkpoint from its own cores, so it must land
    # on target_finetuned; a gap means the bases do not belong to that run.
    native_acc = results["arms"].get("target_native", {}).get("top1_at_1")
    tuned_acc = results["arms"].get("target_finetuned", {}).get("top1")
    if native_acc is not None and tuned_acc is not None:
        gap = abs(native_acc - tuned_acc)
        print(f"\nconsistency: |target_native - target_finetuned| = {gap:.4f}"
              + ("" if gap < 5e-3 else "   <-- LARGE: the bases likely come from a different run"))
        results["native_vs_finetuned_gap"] = gap

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2))
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
