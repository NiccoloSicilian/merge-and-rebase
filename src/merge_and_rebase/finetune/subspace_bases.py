"""Selected subspaces for merge-aware expert training.

Each eligible matrix is confined to a subspace fixed before training:

    W = W_0 + U C V^T

with ``U`` and ``V`` frozen and ``C`` the only trainable tensor. The delta is
therefore rank <= k with its row and column spaces pinned, by construction
rather than by penalty. Where DELTA distils linearised behaviour and TAK
penalises curvature-weighted drift, this restricts the hypothesis space.

Choosing the bases
------------------
For each matrix, two gradient Grams are accumulated on the task's own data,

    A_j = E[G^T G]   (n x n, input side)     S_j = E[G G^T]   (m x m, output side)

and the same two on a reference set that is not one of the tasks being merged,
giving ``A_g`` and ``S_g``. The bases are the top-k solutions of the generalised
symmetric-definite eigenproblem

    A_j v = lambda C v,     C = A_g + delta * (tr A_g / n) * I

i.e. the directions the task wants to move along *relative to* the directions
the pre-trained model already uses generically. Those are the ones the other
experts are least likely to claim, which is what makes the resulting task
vectors composable. The same is solved with ``(S_j, S_g)`` for the output side.

The ridge is scaled by the mean eigenvalue of the denominator, so it is
scale-free. It is not cosmetic: where the generic energy is near zero the ratio
diverges and the top eigenvectors would be estimation noise.

``no_reference`` replaces the generic Grams with the identity, which collapses
the generalised problem into the ordinary one: the bases become the top-k
eigenvectors of the task Grams alone, with no selectivity. The ablation
therefore runs through this same code rather than a parallel path.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .unfused_attention import unfused_attention


# ── eligibility ────────────────────────────────────────────────────────────


def eligible_matrices(
    named_params: Sequence[tuple[str, nn.Parameter]],
    target_names: Iterable[str] | None = None,
) -> list[tuple[str, nn.Parameter]]:
    """The 2-D parameters among ``target_names``, in their declared order.

    Restricting to matrices is what makes this comparable with the SVD-based
    mergers, which act on exactly that set. On an open_clip ViT-B/32 visual
    tower it selects 50 tensors: twelve blocks of
    {in_proj, out_proj, c_fc, c_proj} plus the position embedding and the
    output projection. ``conv1`` is 4-D and the LayerNorms and biases are 1-D,
    so none of them are here.
    """

    allowed = None if target_names is None else set(target_names)
    selected = [
        (name, param)
        for name, param in named_params
        if param.dim() == 2 and (allowed is None or name in allowed)
    ]
    if not selected:
        raise RuntimeError(
            "the subspace strategy selected zero matrices; check "
            "strategy.params.trainable_params and that the target module has "
            "2-D weights"
        )
    return selected


def rank_for(shape: tuple[int, int], k: int, one_sided: bool) -> int:
    """``k`` clamped to the tensor, so a short side cannot be asked for more
    directions than it has. A 50x768 position embedding lands on 50."""

    rows, columns = shape
    return min(k, columns) if one_sided else min(k, rows, columns)


# ── the eigenproblem ───────────────────────────────────────────────────────


def reference_whitener(denominator: torch.Tensor, delta: float) -> torch.Tensor:
    """``R^-1`` for the ridged reference Gram ``C = Q + ridge = R R^T``.

    Shared by the two things that need the reference's metric: the whitening
    that reduces the generalised eigenproblem to a symmetric one, and the
    reference-only ablation, which draws its directions as ``R^-T g`` so the
    sample is isotropic in that metric -- amplifying exactly the directions
    where the generic model has little energy.
    """

    size = denominator.shape[0]
    Q = denominator.double().cpu()
    C = Q + delta * (torch.diagonal(Q).sum() / size) * torch.eye(size, dtype=torch.float64)
    C = 0.5 * (C + C.T)
    try:
        R = torch.linalg.cholesky(C)
    except Exception:
        # Not positive definite at this ridge: floor the eigenvalues instead,
        # which regularises where it is needed rather than uniformly.
        values, vectors = torch.linalg.eigh(C)
        floor = max(float(values.max()) * 1e-10, 1e-30)
        C = vectors @ torch.diag(values.clamp_min(floor)) @ vectors.T
        R = torch.linalg.cholesky(0.5 * (C + C.T))
    return torch.linalg.solve_triangular(R, torch.eye(size, dtype=torch.float64), upper=False)


def random_in_reference_metric(
    denominator: torch.Tensor, k: int, delta: float, generator: torch.Generator
) -> torch.Tensor:
    """``k`` random orthonormal directions, drawn in the reference's metric.

    ``R^-T g`` has covariance ``C^-1``, so a direction the generic model
    barely uses is sampled with a weight inversely proportional to its generic
    energy. The span is random -- different per task, overlapping at chance --
    but tilted away from the generic subspace. No task statistic is read.
    """

    inverse = reference_whitener(denominator, delta)
    draw = torch.randn(inverse.shape[0], k, generator=generator, dtype=torch.float64)
    return torch.linalg.qr(inverse.T @ draw)[0].float()


def top_directions(
    numerator: torch.Tensor,
    denominator: torch.Tensor,
    k: int,
    delta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k of ``P v = lambda C v`` with ``C = Q + ridge``.

    Reduced to a symmetric problem by whitening: with ``C = R R^T`` and
    ``v = R^-T w``,  ``P R^-T w = lambda R w  =>  (R^-1 P R^-T) w = lambda w``.
    The generalised eigenvectors are C-orthogonal rather than orthonormal, so a
    QR follows; it changes the basis but not the span, and the parametrisation
    depends only on the span because the core is free.
    """

    size = numerator.shape[0]
    P = numerator.double().cpu()
    # Grams are symmetric in exact arithmetic, but accumulation leaves them
    # asymmetric at roundoff level and the factorisation assumes otherwise.
    P = 0.5 * (P + P.T)
    inverse = reference_whitener(denominator, delta)
    reduced = inverse @ P @ inverse.T
    reduced = 0.5 * (reduced + reduced.T)
    values, vectors = torch.linalg.eigh(reduced)
    order = torch.argsort(values, descending=True)
    basis = torch.linalg.qr(inverse.T @ vectors[:, order[:k]])[0]
    # The whole spectrum, descending -- not just the k kept. Choosing k from
    # the data means asking where the eigenvalues stop being worth keeping, and
    # that question cannot be answered from the k you already decided on.
    return basis.float(), values[order].float()


def energy_ratio(
    basis: torch.Tensor, numerator: torch.Tensor, denominator: torch.Tensor
) -> tuple[float, float, float]:
    """``(tr B^T P B / tr P) / (tr B^T Q B / tr Q)``: captured task energy over
    captured generic energy. About 1.0 for a basis that knows nothing."""

    B = basis.double().cpu()
    P = numerator.double().cpu()
    Q = denominator.double().cpu()
    own = float(torch.trace(B.T @ P @ B) / torch.trace(P))
    generic = float(torch.trace(B.T @ Q @ B) / torch.trace(Q))
    return own, generic, own / max(generic, 1e-30)


def subspace_overlap(left: torch.Tensor, right: torch.Tensor) -> float:
    """``||L^T R||_F^2 / k``, the mean squared principal cosine between two
    k-dimensional subspaces.

    Depends only on the spans, since ``||L^T R||_F^2 = ||P_L P_R||_F^2`` for the
    orthogonal projectors. For independent Haar-random subspaces its
    expectation is ``k/n``, which is the reference level: 0.083 at k=64 in 768
    dimensions, not zero.
    """

    return float((left.T @ right).pow(2).sum()) / left.shape[1]


# ── gradient statistics ────────────────────────────────────────────────────


def input_modules(
    model: nn.Module,
    matrices: Sequence[tuple[str, nn.Parameter]],
    probe: Callable[[], Any] | None = None,
    overrides: Mapping[str, nn.Module] | None = None,
) -> tuple[dict[str, nn.Module], list[str]]:
    """Map each matrix to the module whose forward input it multiplies.

    A weight ``W`` of a module ``m`` is applied to ``m``'s input, so a forward pre-hook on ``m``
    sees exactly the ``H`` whose covariance we want. On an open_clip ViT-B/32 visual tower that
    reaches 36 of the 48 block matrices unaided: the 24 MLP ``Linear`` weights, plus the 12 fused
    ``in_proj_weight`` tensors, whose input *is* the attention module's input. The 12
    ``out_proj.weight`` are not among them -- ``F.multi_head_attention_forward`` applies out_proj
    functionally, so that submodule is never called and has no observable input at all. Pass
    ``overrides`` from :func:`~merge_and_rebase.finetune.unfused_attention.unfused_attention` to
    give both attention matrices a real boundary and take the count to 48.

    Holding the tensor is not sufficient evidence, which is the trap here: ``proj`` and
    ``positional_embedding`` are attributes of the ``VisionTransformer`` itself, so a name-based
    match hands them the root module, whose forward input is the image rather than the 768-wide
    activation they act on. ``proj`` is applied as ``x @ proj`` on the pooled feature and
    ``positional_embedding`` is *added* rather than multiplied, so no input covariance is defined
    for it at all.

    So the candidate is confirmed by observation, not by naming: ``probe`` runs one forward with
    recording hooks, and a module is kept only when the input it actually receives has the width
    the weight consumes. Without a probe the check falls back to what can be settled statically,
    which is ``Linear.in_features``.
    """

    owners = dict(model.named_modules())
    candidates: dict[str, nn.Module] = {}
    unresolved: list[str] = []
    widths: dict[str, int] = {}
    for name, param in matrices:
        # An override names the module that now receives this weight's input
        # -- see unfused_attention, which gives the attention matrices the
        # boundary nn.MultiheadAttention denies them. Still confirmed by the
        # probe below like any other candidate.
        override = overrides.get(name) if overrides else None
        if override is not None:
            candidates[name] = override
            widths[name] = int(param.shape[1])
            continue
        owner_name = name.rsplit(".", 1)[0] if "." in name else ""
        owner = owners.get(owner_name)
        leaf = name.rsplit(".", 1)[-1]
        if owner is not None and owner is not model and getattr(owner, leaf, None) is param:
            candidates[name] = owner
            widths[name] = int(param.shape[1])
        else:
            unresolved.append(name)

    if probe is None:
        resolved = {}
        for name, owner in candidates.items():
            if isinstance(owner, nn.Linear) and owner.in_features != widths[name]:
                unresolved.append(name)
            else:
                resolved[name] = owner
        return resolved, sorted(unresolved)

    observed: dict[str, int] = {}
    handles = []
    for name, owner in candidates.items():
        def record(_module, args, _name=name):
            if args and isinstance(args[0], torch.Tensor):
                observed.setdefault(_name, int(args[0].shape[-1]))
        handles.append(owner.register_forward_pre_hook(record))
    try:
        with torch.no_grad():
            probe()
    finally:
        for handle in handles:
            handle.remove()

    resolved = {}
    for name, owner in candidates.items():
        if observed.get(name) == widths[name]:
            resolved[name] = owner
        else:
            unresolved.append(name)
    return resolved, sorted(unresolved)


@torch.enable_grad()
def accumulate_grams(
    *,
    model: nn.Module,
    matrices: Sequence[tuple[str, nn.Parameter]],
    loader: Iterable[Any],
    batches: int,
    kind: str,
    device: torch.device,
    generator: torch.Generator | None = None,
    log: Callable[[str], None] | None = None,
    objective: Callable[..., torch.Tensor] | None = None,
    micro_batches: int = 1,
    need_outputs: bool = True,
    input_statistic: str = "gradient",
    output_statistic: str = "gradient",
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int]:
    """``E[G^T G]`` and ``E[G G^T]`` over ``batches`` aggregated-batch gradients.

    Per-sample Grams would be sharper and cost one backward per sample; the
    batch gradient is dominated by the mean direction, which is the one the
    optimizer actually follows.

    ``micro_batches`` decides how wide that mean is. The loss is a sum over the
    samples and gradients add, so accumulating ``m`` loader batches before
    forming ``G^T G`` gives exactly the Gram of one batch ``m`` times larger, at
    the memory of one. That matters because the width is not a free knob: at
    ``m=1`` with a loader batch of 4 the Gram keeps most of the per-sample
    variance, while vision's batch of 128 produces a mean-dominated estimate --
    a different quantity, not a less noisy one.

    Every micro-batch draws its own probe direction, deliberately. Sharing one
    ``r`` across the aggregate would reproduce a wide batch exactly, which is
    what the task objective wants, but the reference term is a Hutchinson
    estimate of ``J^T J`` whose error falls as one over the root of the number
    of independent ``r``: aggregating 32 batches under a shared direction cost
    a factor of 20 in probe diversity and drove the selected generic energy
    below the ridge, where the choice of basis stops being made by the data.

    One caveat on magnitude: an objective that averages over its batch -- the
    task cross entropy does -- yields an accumulated gradient ``micro`` times
    the wide batch's, same direction. The Gram is then scaled by ``micro^2``
    uniformly, which ``top_directions`` is invariant to because it solves
    ``P v = lambda C v`` and both sides, the ridge included, carry the same
    factor. Everything reported (``energy_ratio``, ``sel``) is a ratio too. The
    scale is not corrected here because the reference probe sums instead of
    averaging, so no single correction is right for both.

    ``need_outputs=False`` skips ``E[G G^T]`` entirely, for a ``one_sided``
    run that will never look at it.

    ``kind='task'``      : the task's own cross entropy.
    ``kind='reference'`` : ``r^T f(x)`` with a fresh random ``r`` per batch.
    Label-free, so the reference set needs no usable label space, and averaging
    over ``r`` probes the whole output Jacobian instead of one direction. That
    matters because a reference set such as ImageNet-21k has a label space the
    task head cannot score.

    ``objective`` overrides both, as ``objective(model, batch, device,
    generator)`` returning a scalar. Vision batches are ``(images, labels)``
    pairs read through ``model(images)``; a text model takes
    ``input_ids``/``attention_mask`` and returns its own loss, so it supplies
    its own objective rather than bending this one.
    """

    inputs = {
        name: torch.zeros(param.shape[1], param.shape[1], device=device, dtype=torch.float32)
        for name, param in matrices
    }
    # ``one_sided`` reads only the input Grams, and on a wide MLP the output
    # side is the expensive half: on Llama-3.2-1B the gate and up projections
    # carry an 8192x8192 output Gram each, 8.8 GB over the stack that nothing
    # would ever index. Allocating them regardless is what turned a one-sided
    # run into an out-of-memory on a 24 GB card.
    outputs = (
        {
            name: torch.zeros(param.shape[0], param.shape[0], device=device, dtype=torch.float32)
            for name, param in matrices
        }
        if need_outputs
        else {}
    )
    ALLOWED = {"gradient", "activation", "per_sample", "per_token"}
    statistic = str(input_statistic).strip().lower()
    out_statistic = str(output_statistic).strip().lower()
    for label, value in (("input_statistic", statistic), ("output_statistic", out_statistic)):
        if value not in ALLOWED:
            raise ValueError(f"{label} must be one of {sorted(ALLOWED)}, got {value!r}")
    # Which forms need the per-example delta as well as the input. The weight
    # gradient of one example is rank one, G_i = delta_i x_i^T, so the exact
    # per-example second moments follow from x and delta alone -- no per-sample
    # gradient is ever materialised, and one backward still suffices:
    #     G_i^T G_i = ||delta_i||^2 x_i x_i^T
    #     G_i G_i^T = ||x_i||^2 delta_i delta_i^T
    # The batch form the default uses is instead the Gram of the *summed*
    # gradient, sum_{i,j} (delta_i . delta_j) x_i x_j^T, whose i != j terms are
    # not a covariance of anything and which contributes one effective sample
    # per batch rather than B or B*L.
    GRAD_FORMS = {"per_sample", "per_token"}
    needs_delta = statistic in GRAD_FORMS or (need_outputs and out_statistic in GRAD_FORMS)
    hook_sides = (
        statistic != "gradient" or (need_outputs and out_statistic != "gradient")
    )

    # Which names the input Gram comes from the activations for, and which keep
    # the gradient form. Empty in the default mode, so nothing below changes.
    # The two attention matrices have no module boundary of their own, so
    # neither x nor delta is observable for them -- see unfused_attention.
    # Route them through nn.Linear for the duration of the statistics pass.
    # The shim shares the Parameter objects, so .grad accumulates exactly
    # where it did before and the fused 3C x C parameterisation is untouched;
    # the model is restored on the way out, exception or not.
    with contextlib.ExitStack() as stack:
        overrides: Mapping[str, nn.Module] = (
            stack.enter_context(unfused_attention(model, log=log)) if needs_delta else {}
        )
        activation_names: set[str] = set()
        handles: list[Any] = []
        # Bound before the branch, not inside it: the default path never enters
        # the hook block and would otherwise find these unbound on the way out.
        stashed: dict[str, torch.Tensor] = {}
        delta_ok: set[str] = set()
        # The example count of the batch currently in flight, read by the
        # per_sample hook to confirm which axis it is grouping over.
        in_flight: dict[str, int] = {}
        if hook_sides:
            # One probe forward settles which modules actually receive the width
            # their weight consumes; a name match alone would hand the root module
            # the tensors it merely holds.
            def _probe() -> None:
                try:
                    batch = next(iter(loader))
                except StopIteration as exc:
                    raise RuntimeError("the loader is empty; cannot probe input widths") from exc
                if objective is not None:
                    objective(model, batch, device, generator)
                else:
                    model(batch[0].to(device, non_blocking=True))

            # A shuffling DataLoader draws a fresh base seed from the global RNG on
            # every iter() call, so probing with one would hand the real iterator a
            # different permutation and silently change which batches the statistics
            # are built from -- enough, measurably, to move the basis further than
            # the choice of statistic does. Restore the stream the probe consumed.
            rng_state = torch.get_rng_state()
            cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            try:
                resolved, unresolved = input_modules(
                    model, matrices, probe=_probe, overrides=overrides
                )
            finally:
                torch.set_rng_state(rng_state)
                if cuda_state is not None:
                    torch.cuda.set_rng_state_all(cuda_state)
            activation_names = set(resolved)
            if unresolved and log is not None:
                log(
                    f"activation statistic (in={statistic}, out={out_statistic}): "
                    f"{len(resolved)} matrices hooked, "
                    f"{len(unresolved)} have no input module and keep the gradient Gram "
                    f"({', '.join(unresolved[:3])}{'...' if len(unresolved) > 3 else ''})"
                )
            widths = {name: param.shape[1] for name, param in matrices}
            heights = {name: param.shape[0] for name, param in matrices}
            weights = {name: param for name, param in matrices}
            # A matrix whose module boundary does not expose the delta its own
            # output carries keeps the batch form. With the attention unfused
            # above, every block matrix has such a boundary; this is the net
            # that catches architectures the shim does not reach.

            def _make_hook(name: str):
                def hook(_module, args):
                    if not args:
                        return
                    activations = args[0]
                    if not isinstance(activations, torch.Tensor):
                        return
                    if activations.shape[-1] != widths[name]:
                        raise RuntimeError(
                            f"{name}: hooked input has width {activations.shape[-1]} but the weight "
                            f"expects {widths[name]}; the parameter was mapped to the wrong module"
                        )
                    with torch.no_grad():
                        flat = activations.detach().reshape(-1, activations.shape[-1]).float()
                        if needs_delta:
                            # Keep the shape: per_sample needs the example axis.
                            stashed[name] = activations.detach().float()
                        if statistic == "activation":
                            inputs[name] += flat.T @ flat
                        if need_outputs and out_statistic == "activation":
                            # E[y y^T] with y = W_0 x, computed rather than hooked:
                            # in_proj's output is internal to the attention module
                            # and never reaches its boundary, while x is available
                            # for every matrix. Note E[y y^T] = W E[x x^T] W^T
                            # exactly, so this side carries nothing the input side
                            # and W_0 do not already determine -- it drops the
                            # gradient information rather than adding to it.
                            projected = flat @ weights[name].detach().float().T
                            outputs[name] += projected.T @ projected
                return hook

            def _make_backward_hook(name: str):
                def hook(_module, _grad_input, grad_output):
                    if not grad_output or not isinstance(grad_output[0], torch.Tensor):
                        return
                    delta = grad_output[0]
                    activations = stashed.pop(name, None)
                    if activations is None or delta.shape[-1] != heights[name]:
                        return
                    delta_ok.add(name)
                    with torch.no_grad():
                        d = delta.detach().float()
                        if statistic == "per_token" or out_statistic == "per_token":
                            xf = activations.reshape(-1, activations.shape[-1])
                            df = d.reshape(-1, d.shape[-1])
                            if statistic == "per_token":
                                inputs[name] += (xf * df.pow(2).sum(1, keepdim=True)).T @ xf
                            if need_outputs and out_statistic == "per_token":
                                outputs[name] += (df * xf.pow(2).sum(1, keepdim=True)).T @ df
                        if statistic == "per_sample" or out_statistic == "per_sample":
                            # sum_i x_i^T (d_i d_i^T) x_i, and its transpose-side
                            # twin. Grouping by example keeps the within-example
                            # token cross terms, which belong there: one example's
                            # weight gradient really is the sum over its tokens.
                            x3 = activations if activations.dim() == 3 else activations.unsqueeze(1)
                            d3 = d if d.dim() == 3 else d.unsqueeze(1)
                            # Dim 0 has to be the example axis. open_clip runs the
                            # stack batch-first by default and this repo never asks
                            # otherwise, but Transformer takes batch_first=False and
                            # under (token, batch, dim) the einsum below would group
                            # by token position instead -- a wrong Gram, no error,
                            # nothing in the logs. Checked against the batch the
                            # loop actually fed in, so it holds whatever the layout
                            # happens to be.
                            expected = in_flight.get("examples")
                            if expected is not None and x3.shape[0] != expected:
                                raise RuntimeError(
                                    f"{name}: per-sample statistics need the example axis first, but "
                                    f"the hooked tensor is {tuple(x3.shape)} against a batch of "
                                    f"{expected} examples; the model is running sequence-first and "
                                    f"this would group by token position"
                                )
                            if statistic == "per_sample":
                                inputs[name] += torch.einsum(
                                    "bli,blm,bmj->ij", x3, d3 @ d3.transpose(1, 2), x3
                                )
                            if need_outputs and out_statistic == "per_sample":
                                outputs[name] += torch.einsum(
                                    "bli,blm,bmj->ij", d3, x3 @ x3.transpose(1, 2), d3
                                )
                return hook

            for name, module in resolved.items():
                handles.append(module.register_forward_pre_hook(_make_hook(name)))
                if needs_delta:
                    handles.append(module.register_full_backward_hook(_make_backward_hook(name)))

        was_training = model.training
        model.eval()
        iterator = iter(loader)
        seen = 0
        micro = max(1, int(micro_batches))
        for index in range(batches):
            model.zero_grad(set_to_none=True)
            for _ in range(micro):
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(loader)
                    batch = next(iterator)
                if needs_delta:
                    leading = batch[0] if isinstance(batch, (list, tuple)) and batch else None
                    if isinstance(leading, torch.Tensor) and leading.dim() > 0:
                        in_flight["examples"] = int(leading.shape[0])
                if objective is not None:
                    loss = objective(model, batch, device, generator)
                else:
                    images, labels = batch[0], batch[1]
                    images = images.to(device, non_blocking=True)
                    output = model(images)
                    if kind == "task":
                        loss = F.cross_entropy(output, labels.to(device, non_blocking=True))
                    else:
                        normalized = output / (output.norm(dim=-1, keepdim=True) + 1e-8)
                        probe = torch.randn(
                            normalized.shape[-1], device=device, dtype=torch.float32,
                            generator=generator,
                        )
                        loss = (normalized.float() @ probe).sum()
                # Inside the micro loop on purpose: the gradients accumulate into
                # .grad, so one Gram term below is formed from all `micro` batches.
                loss.backward()
            with torch.no_grad():
                for name, param in matrices:
                    if param.grad is None:
                        continue
                    gradient = param.grad.float()
                    served_in = name in activation_names and (
                        statistic == "activation" or (statistic in GRAD_FORMS and name in delta_ok)
                    )
                    served_out = name in activation_names and (
                        out_statistic == "activation"
                        or (out_statistic in GRAD_FORMS and name in delta_ok)
                    )
                    if not served_in:
                        inputs[name] += gradient.T @ gradient
                    if need_outputs and not served_out:
                        outputs[name] += gradient @ gradient.T
            seen += 1
            if log is not None and (index + 1) % 10 == 0:
                log(f"{kind} statistics: {index + 1}/{batches} batches")
        if needs_delta and log is not None:
            log(
                f"per-sample statistics: {len(delta_ok)} of {len(activation_names)} hooked "
                f"matrices exposed their own delta; the rest kept the batch Gram"
            )
        for handle in handles:
            handle.remove()
        stashed.clear()
        model.zero_grad(set_to_none=True)
        model.train(was_training)
        # These forwards ran with gradients enabled, so the runtime feature cache now
        # holds non-leaf tensors. Release them here, where they were created, rather
        # than leaving them for whatever runs next.
        from .strategies._subspace_parameterization import clear_runtime_feature_cache

        clear_runtime_feature_cache(model)
        for name in inputs:
            # The hooks fire once per forward and the gradient term once per
            # aggregated batch, so the two are divided by different counts. The
            # basis does not depend on either -- the generalised problem is
            # invariant to the numerator's scale and the ridge is relative to the
            # denominator's own trace -- but the reported diagnostics are easier to
            # read when both sides are per-batch means.
            hooked = name in activation_names and (name in delta_ok or not needs_delta)
            in_micro = micro if (hooked and statistic != "gradient") else 1
            out_micro = micro if (hooked and out_statistic != "gradient") else 1
            inputs[name] /= max(seen, 1) * in_micro
            if need_outputs:
                outputs[name] /= max(seen, 1) * out_micro
        return inputs, outputs, seen


# ── assembly ───────────────────────────────────────────────────────────────


def solve_bases(
    *,
    matrices: Sequence[tuple[str, nn.Parameter]],
    task_inputs: Mapping[str, torch.Tensor],
    task_outputs: Mapping[str, torch.Tensor],
    reference_inputs: Mapping[str, torch.Tensor],
    reference_outputs: Mapping[str, torch.Tensor],
    k: int,
    delta: float,
    one_sided: bool,
    seed: int,
    no_reference: bool,
    log: Callable[[str], None] | None = None,
    save_spectrum: bool = False,
) -> tuple[
    dict[str, dict[str, torch.Tensor | None]],
    dict[str, dict[str, float]],
    dict[str, dict[str, torch.Tensor]],
]:
    """One eigenproblem per matrix per side, plus the diagnostics that say
    whether the result is selective at all."""

    bases: dict[str, dict[str, torch.Tensor | None]] = {}
    report: dict[str, dict[str, float]] = {}
    spectra: dict[str, dict[str, torch.Tensor]] = {}
    random = torch.Generator().manual_seed(seed + 2)
    for index, (name, param) in enumerate(matrices, 1):
        rows, columns = int(param.shape[0]), int(param.shape[1])
        rank = rank_for((rows, columns), k, one_sided)
        basis, values_in = top_directions(
            task_inputs[name], reference_inputs[name], rank, delta
        )
        # lambda normalised by the level a random direction reaches, so 1.0
        # means "no better than chance" on every matrix regardless of scale --
        # the same convention `sel` already uses, but per direction.
        scale_in = float(
            torch.diagonal(task_inputs[name]).sum()
            / max(float(torch.diagonal(reference_inputs[name]).sum()), 1e-30)
        )
        normalised_in = values_in / max(scale_in, 1e-30)
        row: dict[str, float] = {"rank": float(rank)}
        row["lam_cut_in"] = float(normalised_in[rank - 1])
        row["lam_top_in"] = float(normalised_in[0])
        if save_spectrum:
            spectra.setdefault(name, {})["input"] = normalised_in.cpu()
        row["own_in"], row["generic_in"], row["sel_in"] = energy_ratio(
            basis, task_inputs[name], reference_inputs[name]
        )
        reference = torch.linalg.qr(torch.randn(columns, rank, generator=random))[0]
        row["own_in_random"], _, row["sel_in_random"] = energy_ratio(
            reference, task_inputs[name], reference_inputs[name]
        )
        output_basis = None
        if not one_sided:
            output_basis, values_out = top_directions(
                task_outputs[name], reference_outputs[name], rank, delta
            )
            scale_out = float(
                torch.diagonal(task_outputs[name]).sum()
                / max(float(torch.diagonal(reference_outputs[name]).sum()), 1e-30)
            )
            normalised_out = values_out / max(scale_out, 1e-30)
            row["lam_cut_out"] = float(normalised_out[rank - 1])
            row["lam_top_out"] = float(normalised_out[0])
            if save_spectrum:
                spectra.setdefault(name, {})["output"] = normalised_out.cpu()
            row["own_out"], row["generic_out"], row["sel_out"] = energy_ratio(
                output_basis, task_outputs[name], reference_outputs[name]
            )
            reference = torch.linalg.qr(torch.randn(rows, rank, generator=random))[0]
            row["own_out_random"], _, row["sel_out_random"] = energy_ratio(
                reference, task_outputs[name], reference_outputs[name]
            )
        bases[name] = {"basis": basis.cpu(), "output_basis": None if output_basis is None else output_basis.cpu()}
        report[name] = row
        if log is not None and (index % 16 == 0 or index == len(matrices)):
            log(f"eigenproblems: {index}/{len(matrices)} matrices")

    def median(key: str) -> float:
        values = sorted(r[key] for r in report.values() if key in r and not math.isnan(r[key]))
        return values[len(values) // 2] if values else float("nan")

    if log is not None:
        if no_reference:
            # The generic energy of an orthonormal basis against the identity
            # is rank/size, so 'sel' reads as concentration of task energy
            # relative to a random subspace, not selectivity.
            log("no_reference ablation: the denominator is the identity, so 'sel' reads as")
            log("  concentration of task energy against a random basis, not selectivity")
        sides = [("input", "_in")] + ([] if one_sided else [("output", "_out")])
        log(f"basis report (medians over {len(matrices)} matrices, k={k}, delta={delta:g})")
        for label, suffix in sides:
            log(
                f"  {label:7s} own={median('own' + suffix):.4f} "
                f"generic={median('generic' + suffix):.2e} "
                f"sel={median('sel' + suffix):.2f} "
                f"| random own={median('own' + suffix + '_random'):.4f} "
                f"sel={median('sel' + suffix + '_random'):.2f}"
            )
        selectivity = median("sel_in")
        if no_reference:
            log(f"  ablation: median concentration {selectivity:.2f}x on the input side")
        elif selectivity <= 1.5:
            log(
                "  WARNING: not selective (sel ~ 1, no better than random). Raise "
                "delta, change the reference datasets, or use more batches."
            )
        else:
            log(f"  selective: median sel={selectivity:.2f} against about 1.0 for random")
        log(
            f"  lambda normalised: top={median('lam_top_in'):.1f} "
            f"at the cut (k={k})={median('lam_cut_in'):.2f}  [1.0 = random]"
        )
        if save_spectrum:
            log(f"  full spectra saved for {len(spectra)} matrices")
    return bases, report, spectra


def cache_key(
    *,
    model_name: str,
    pretrained: str,
    task: str,
    k: int,
    delta: float,
    one_sided: bool,
    no_reference: bool,
    batches: int,
    no_task: bool = False,
    input_statistic: str = "gradient",
    output_statistic: str = "gradient",
    reference_objective: str = "probe",
    reference_datasets: Sequence[str],
    seed: int,
    gram_batch_size: int = 0,
    head_warmup_steps: int = 0,
) -> str:
    """A name carrying every knob that changes the bases, so two settings can
    never share a file."""

    knobs: dict[str, Any] = {
        "model": model_name,
        "pretrained": pretrained,
        "task": task,
        "k": k,
        "delta": delta,
        "one_sided": one_sided,
        "no_reference": no_reference,
        "batches": batches,
        "reference": list(reference_datasets),
        "seed": seed,
    }
    # Added only when set, so the keys of callers that do not use them -- the
    # vision path -- keep pointing at the bases already on disk.
    if no_task:
        knobs["no_task"] = True
    if input_statistic != "gradient":
        knobs["input_statistic"] = input_statistic
    if output_statistic != "gradient":
        knobs["output_statistic"] = output_statistic
    if reference_objective != "probe":
        knobs["reference_objective"] = reference_objective
    if gram_batch_size:
        knobs["gram_batch_size"] = gram_batch_size
    if head_warmup_steps:
        knobs["head_warmup_steps"] = head_warmup_steps
    payload = json.dumps(knobs, sort_keys=True)
    digest = hashlib.sha256(payload.encode()).hexdigest()[:16]
    parts = [task, f"k{k}", f"d{delta:g}"]
    if gram_batch_size:
        parts.append(f"b{gram_batch_size}")
    if head_warmup_steps:
        parts.append(f"w{head_warmup_steps}")
    if one_sided:
        parts.append("1s")
    if no_reference:
        parts.append("noref")
    if no_task:
        parts.append("notask")
    # Name the statistic rather than flagging "not the default", so three
    # non-default forms do not all read as the same file.
    short = {"activation": "act", "per_sample": "psamp", "per_token": "ptok"}
    if input_statistic != "gradient":
        parts.append(short.get(input_statistic, input_statistic))
    if output_statistic != "gradient":
        parts.append(short.get(output_statistic, output_statistic) + "out")
    if reference_objective != "probe":
        parts.append("reflbl")
    return "subspace_" + "_".join(parts) + f"_{digest}.pt"


def load_cached(
    path: Path, matrices: Sequence[tuple[str, nn.Parameter]]
) -> dict[str, dict[str, torch.Tensor | None]] | None:
    """Return cached bases, or None when there is nothing usable on disk.

    A cache built for a different tensor set is refused rather than silently
    used for the matrices it happens to cover: a basis missing for one matrix
    would leave it untrained with nothing saying so.
    """

    if not path.exists():
        return None
    blob = torch.load(path, map_location="cpu", weights_only=False)
    bases = blob.get("bases") if isinstance(blob, Mapping) else None
    if not isinstance(bases, Mapping):
        raise ValueError(f"{path} is not a subspace basis file")
    missing = [name for name, _ in matrices if name not in bases]
    if missing:
        raise ValueError(
            f"{path} covers {len(bases)} matrices but this model needs "
            f"{len(matrices)}; first missing: {missing[0]}. Delete the file or "
            f"set strategy.params.subspace.rebuild=true."
        )
    return dict(bases)


def save_cached(
    path: Path,
    *,
    bases: Mapping[str, dict[str, torch.Tensor | None]],
    report: Mapping[str, dict[str, float]],
    meta: Mapping[str, Any],
    spectra: Mapping[str, dict[str, torch.Tensor]] | None = None,
) -> None:
    """Write the bases, plus the diagnostics beside them.

    The spectra go only into the ``.pt``: a full eigenvalue list per matrix per
    side is of order a million numbers, which belongs in a tensor file and not
    in the JSON sidecar meant to be read.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    payload: dict[str, Any] = {
        "bases": dict(bases), "report": dict(report), "meta": dict(meta),
    }
    if spectra:
        payload["spectra"] = {k: dict(v) for k, v in spectra.items()}
    torch.save(payload, temporary)
    temporary.replace(path)
    with path.with_suffix(".json").open("w") as handle:
        json.dump({"meta": dict(meta), "report": dict(report)}, handle, indent=2)
