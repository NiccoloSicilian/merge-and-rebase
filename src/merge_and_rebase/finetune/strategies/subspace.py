"""Merge-aware training by confining each expert update to a selected subspace.

``strategy.name = "subspace"``. Every eligible matrix is reparametrised as
``W = W_0 + U C V^T`` with ``U`` and ``V`` frozen bases fixed before training
and ``C`` the only trainable tensor, so the delta is rank <= k with its row and
column spaces pinned by construction rather than by penalty.

The bases come from gradient statistics at the pre-trained weights: the Grams
of the task's own gradients against the Grams of a reference set that is not
one of the tasks being merged. See ``finetune/subspace_bases.py`` for the
eigenproblem and its diagnostics.

Configuration, under ``strategy.params.subspace``:

    k                   subspace dimension per side (default 64)
    delta               ridge on the reference Gram (default 0.01)
    batches             gradient batches for the task statistics (default 30)
    reference_batches   gradient batches for the reference set (default: batches)
    reference_datasets  reference task names, e.g. ["ImageNet21KP"]
    one_sided           restrict only the input side, delta = C V^T
    no_reference        ablation: use the identity instead of the reference Grams
    include_non_matrices  also train the non-2-D tensors in the trainable set
    diagonal_core       C = diag(c): k parameters per matrix instead of k^2
    cache_dir           where bases are cached (default: <out_dir>/subspace_bases)
    rebuild             recompute even when a cached file exists
"""

from __future__ import annotations

from collections.abc import Callable
import zlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim

from merge_and_rebase.finetune.schedulers import build_lr_scheduler
from merge_and_rebase.models.parameter_subsets import (
    _visual_local_name,
    resolve_parameter_subset,
)

from .. import subspace_bases as sb
from ._subspace_parameterization import bind_subspace_parameterization
from .base import build_optimizer
from .registry import register


_DEFAULTS: dict[str, Any] = {
    "k": 64,
    "delta": 1e-2,
    "batches": 30,
    "reference_batches": 0,
    "reference_datasets": (),
    "one_sided": False,
    "no_reference": False,
    "include_non_matrices": False,
    # Ablation: Haar-random orthonormal bases instead of solved ones, same
    # shapes and the same rank budget. `no_reference` still selects from the
    # task's own statistics; this selects nothing at all, so it is what
    # separates "the rank constraint helps merging" from "our criterion
    # helps". Skips the gradient statistics entirely, since nothing reads
    # them.
    "random_bases": False,
    # Ablation: keep the reference, drop the task. The basis is drawn at
    # random in the reference's metric, so it avoids the generic subspace
    # without ever reading where the task wants to go. Together with
    # `no_reference`, which keeps the task and drops the reference, it splits
    # the criterion into its numerator and its denominator.
    "reference_only": False,
    # Ablation: the deterministic limit of `reference_only`. A_j = I turns the
    # generalised problem into C_g v = (1/lambda) v, so the kept directions are
    # the BOTTOM-k eigenvectors of the reference Gram: the ones the generic
    # model uses least, chosen without reading the task at all.
    #
    # Weaker than `reference_only` as an experiment, and deliberately so. A_g is
    # shared, so every expert receives the identical basis and their deltas
    # collide in one subspace; a drop in merged accuracy then confounds "no task
    # information" with "no basis diversity". `reference_only` randomises per
    # task to separate exactly those. Keep it for the lower bound it gives on
    # rho, not as a claim about the criterion.
    "no_task": False,
    # The input-side Gram. "gradient" is the method as published: A = E[G^T G],
    # which for a linear layer is E[||d||^2 x x^T] -- the input covariance
    # weighted by how much error the example carries. "activation" drops that
    # weighting and uses E[x x^T] directly, the plain second moment of what the
    # layer reads, which is K-FAC's A factor in its standard form. The output
    # side stays E[G G^T] either way.
    # "gradient" is the Gram of the *summed* batch gradient, which carries
    # i != j cross terms that are not a covariance and contributes one
    # effective sample per batch. "per_sample" and "per_token" are the exact
    # second moments at those granularities, obtained from the same single
    # backward because G_i = delta_i x_i^T is rank one:
    #     G_i^T G_i = ||delta_i||^2 x_i x_i^T
    # They cost nothing extra and give B or B*L effective samples instead of 1.
    # "activation" drops the gradient weighting entirely for E[x x^T].
    "input_statistic": "gradient",
    # The output-side Gram. "gradient" is E[G G^T], K-FAC's S factor and the
    # method as published. "activation" is E[y y^T] with y = W_0 x, which makes
    # the whole criterion forward-only and label-free -- but E[y y^T] equals
    # W E[x x^T] W^T exactly, so paired with input_statistic="activation" it
    # carries no information the input side and W_0 do not already determine.
    # Worth running to find out whether the gradient signal is load-bearing,
    # not because the criterion is better motivated.
    "output_statistic": "gradient",
    # What the reference gradients differentiate. "probe" is the method as
    # published: r^T f(x) for a random r, which estimates the output Jacobian
    # and needs no labels, so any image set can serve as the reference.
    # "labels" uses the reference set's own cross entropy instead, which makes
    # the numerator and the denominator the same kind of object -- both are
    # task gradients, differing only in which task -- at the cost of tying
    # "generic" to one specific labelled problem rather than to the model's
    # whole output.
    "reference_objective": "probe",
    # C = diag(c) instead of a free k x k core: the delta becomes
    # sum_i c_i u_i v_i^T, k parameters per matrix instead of k^2. Only
    # meaningful two-sided, since it pairs the i-th output direction with the
    # i-th input one. The bases are unchanged, so a cached basis still applies.
    "diagonal_core": False,
    "cache_dir": None,
    "rebuild": False,
    # Store the full eigenvalue spectrum per matrix in the basis file, so k can
    # be questioned afterwards instead of only assumed. Off by default: it is a
    # diagnostic, and it is not part of the cache key, so turning it on does
    # not invalidate a cached basis -- which also means a cached file written
    # without it will not gain one until `rebuild` is set.
    "save_spectrum": False,
}


@dataclass(frozen=True)
class SubspaceFinetune:
    name: str = "subspace"

    def configure(
        self,
        *,
        model: nn.Module,
        lr: float,
        weight_decay: float,
        warmup_length: int,
        scheduler_name: str = "cosine",
        optimizer: str = "adamw",
        optimizer_cfg: dict | None = None,
        steps: int,
        device: torch.device,
        strategy_cfg: dict | None = None,
        task: str | None = None,
        loaders: Any | None = None,
        build_cfg: Any | None = None,
        batch_size: int = 64,
        num_workers: int = 6,
        val_fraction: float = 0.1,
        seed: int = 42,
        out_dir: Path | str | None = None,
        **kwargs,
    ) -> tuple[optim.Optimizer, Callable[[int], None], dict[str, int]]:
        del kwargs
        settings = _settings(strategy_cfg)
        prefix = f"[{task}] subspace" if task else "subspace"

        def log(message: str) -> None:
            print(f"{prefix}: {message}", flush=True)

        trainable_mode = str(
            _cfg_value(strategy_cfg, "trainable_params", "all_trainable")
        ).strip().lower()
        if trainable_mode not in {"all_trainable", "regularized_only"}:
            raise ValueError(
                "strategy.params.trainable_params must be one of: all_trainable, regularized_only"
            )

        named_params = list(model.named_parameters())
        effective = {name for name, param in named_params if param.requires_grad}
        mode_supported = trainable_mode == "all_trainable"
        if trainable_mode == "regularized_only":
            resolution = resolve_parameter_subset(model, "regularized_only")
            if resolution.supported:
                effective &= set(resolution.parameter_names)
                mode_supported = True

        # Restrict to the visual tower whatever the mode says. Under
        # all_trainable the text tower's token and position embeddings are 2-D
        # and would otherwise be swept in, which would put text parameters into
        # every task vector.
        visual = {name for name, _ in named_params if _visual_local_name(name) is not None}
        if not visual:
            raise RuntimeError(
                "the subspace strategy found no visual-tower parameters; it only "
                "supports vision backbones"
            )
        dropped = len(effective - visual)
        effective &= visual
        if dropped:
            log(f"ignoring {dropped} non-visual trainable tensors")

        matrices = sb.eligible_matrices(named_params, effective)
        log(
            f"{len(matrices)} eligible matrices out of {len(effective)} trainable "
            f"tensors, k={settings['k']}"
            + (" (one-sided)" if settings["one_sided"] else " (both sides)")
        )

        bases = _bases(
            model=model,
            matrices=matrices,
            settings=settings,
            task=task,
            loaders=loaders,
            build_cfg=build_cfg,
            batch_size=batch_size,
            num_workers=num_workers,
            val_fraction=val_fraction,
            seed=seed,
            out_dir=out_dir,
            device=device,
            log=log,
        )

        # Freeze everything the subspace covers, then everything else unless it
        # was explicitly asked for. The non-matrix tensors -- the convolution
        # stem, the LayerNorms, the biases -- are shared by every expert, so
        # leaving them at the pre-trained values is what lets the matrices alone
        # carry the task.
        extra: list[nn.Parameter] = []
        matrix_names = {name for name, _ in matrices}
        for name, param in named_params:
            if name in matrix_names:
                param.requires_grad_(False)
                continue
            keep = settings["include_non_matrices"] and name in effective
            param.requires_grad_(keep)
            if keep:
                extra.append(param)

        before = {name: param.detach().clone() for name, param in matrices}
        cores = bind_subspace_parameterization(
            model=model,
            named_params=named_params,
            bases={name: bases[name] for name, _ in matrices},
            device=device,
            diagonal=settings["diagonal_core"],
        )
        drift = _drift(model, before)
        log(
            f"{sum(core.numel() for core in cores)} trainable core parameters; "
            f"max |W - W_0| at init = {drift:.3e} {'[ok]' if drift < 1e-5 else '[FAIL]'}"
        )
        if drift >= 1e-5:
            raise RuntimeError(
                "the subspace parameterisation does not start at the pre-trained "
                "weights; refusing to train"
            )

        opt_params = list(cores) + extra
        if not opt_params:
            raise RuntimeError("subspace strategy produced zero trainable parameters.")
        opt = build_optimizer(opt_params, optimizer, lr, weight_decay, optimizer_cfg)
        scheduler = build_lr_scheduler(
            opt, name=scheduler_name, base_lrs=lr, warmup_length=warmup_length, steps=steps
        )
        info: dict[str, Any] = {
            "trainable_params": int(sum(p.numel() for p in opt_params)),
            "delta_params": int(sum(core.numel() for core in cores)),
            "trainable_params_fallback": int(
                trainable_mode == "regularized_only" and not mode_supported
            ),
            "parameterization": "subspace",
            "trainable_params_mode": trainable_mode,
            "trainable_params_effective": "all_trainable" if not mode_supported else trainable_mode,
            "scheduler_name": scheduler_name,
            "subspace_matrices": len(matrices),
            "subspace_k": int(settings["k"]),
            "subspace_delta": float(settings["delta"]),
            "subspace_one_sided": bool(settings["one_sided"]),
            "subspace_no_reference": bool(settings["no_reference"]),
            "subspace_input_statistic": str(settings["input_statistic"]),
            "subspace_output_statistic": str(settings["output_statistic"]),
            "subspace_reference_objective": str(settings["reference_objective"]),
            "subspace_non_matrices": len(extra),
        }
        return opt, scheduler, info


def _settings(strategy_cfg: dict | None) -> dict[str, Any]:
    raw = _cfg_value(strategy_cfg, "subspace", {})
    if not isinstance(raw, dict):
        raise ValueError("strategy.params.subspace must be a mapping")
    unknown = set(raw) - set(_DEFAULTS)
    if unknown:
        raise ValueError(
            f"unsupported strategy.params.subspace options: {sorted(unknown)}. "
            f"Available: {sorted(_DEFAULTS)}"
        )
    settings = dict(_DEFAULTS)
    settings.update(raw)
    settings["k"] = int(settings["k"])
    if settings["k"] < 1:
        raise ValueError("strategy.params.subspace.k must be positive")
    settings["delta"] = float(settings["delta"])
    if settings["delta"] < 0:
        raise ValueError("strategy.params.subspace.delta must not be negative")
    settings["batches"] = int(settings["batches"])
    settings["reference_batches"] = int(settings["reference_batches"])
    if settings["batches"] < 1:
        raise ValueError("strategy.params.subspace.batches must be positive")
    references = settings["reference_datasets"]
    if isinstance(references, str):
        references = [item.strip() for item in references.split(",") if item.strip()]
    settings["reference_datasets"] = tuple(references or ())
    settings["one_sided"] = bool(settings["one_sided"])
    settings["no_reference"] = bool(settings["no_reference"])
    settings["include_non_matrices"] = bool(settings["include_non_matrices"])
    settings["random_bases"] = bool(settings["random_bases"])
    settings["reference_only"] = bool(settings["reference_only"])
    settings["no_task"] = bool(settings["no_task"])
    settings["reference_objective"] = str(settings["reference_objective"]).strip().lower()
    if settings["reference_objective"] not in {"probe", "labels"}:
        raise ValueError(
            "strategy.params.subspace.reference_objective must be 'probe' or 'labels', "
            f"got {settings['reference_objective']!r}"
        )
    allowed_statistics = {"gradient", "activation", "per_sample", "per_token"}
    for key in ("input_statistic", "output_statistic"):
        settings[key] = str(settings[key]).strip().lower()
        if settings[key] not in allowed_statistics:
            raise ValueError(
                f"strategy.params.subspace.{key} must be one of "
                f"{sorted(allowed_statistics)}, got {settings[key]!r}"
            )
    settings["diagonal_core"] = bool(settings["diagonal_core"])
    settings["rebuild"] = bool(settings["rebuild"])
    settings["save_spectrum"] = bool(settings["save_spectrum"])
    if settings["reference_only"] and (settings["random_bases"] or settings["no_reference"]):
        raise ValueError(
            "reference_only is already an ablation of the criterion: it keeps "
            "the reference and drops the task. Combining it with random_bases "
            "(which drops both) or no_reference (which drops the reference) "
            "would name one arm and run another"
        )
    if settings["no_task"] and (
        settings["reference_only"] or settings["random_bases"] or settings["no_reference"]
    ):
        raise ValueError(
            "no_task sets A_j = I, which already drops the task. Combining it "
            "with reference_only (the randomised form of the same ablation), "
            "random_bases (which drops both statistics) or no_reference (which "
            "would leave I v = lambda (1+delta) v, an arbitrary basis) would "
            "name one arm and run another"
        )
    if settings["random_bases"] and settings["no_reference"]:
        raise ValueError(
            "random_bases and no_reference are two different ablations; "
            "random_bases already ignores every statistic, so combining them "
            "would only hide which one was meant"
        )
    if settings["random_bases"]:
        # Nothing is estimated, so a reference set would go unread.
        settings["reference_datasets"] = ()
        return settings
    if not settings["no_reference"] and not settings["reference_datasets"]:
        raise ValueError(
            "strategy.params.subspace needs reference_datasets (a task NOT being "
            "merged, e.g. [\"ImageNet21KP\"]), or no_reference=true to run the "
            "ablation without a reference set"
        )
    return settings


def _cfg_value(strategy_cfg: dict | None, key: str, default: Any) -> Any:
    if not isinstance(strategy_cfg, dict):
        return default
    params = strategy_cfg.get("params", None)
    if isinstance(params, dict) and key in params:
        return params[key]
    return strategy_cfg.get(key, default)


def _drift(model: nn.Module, before: dict[str, torch.Tensor]) -> float:
    """max |W - W_0| over the covered matrices, read through the bound forward."""

    getter = getattr(model, "_current_param_map", None)
    if not callable(getter):
        return 0.0
    current = getter()
    with torch.no_grad():
        return max(
            float((current[name].detach().to(tensor.device) - tensor).abs().max())
            for name, tensor in before.items()
        )


_IMAGE_COLUMNS = ("image", "jpg", "png", "webp", "img", "jpeg")
_LABEL_COLUMNS = ("label", "cls", "class", "fine_label", "coarse_label")


def _reference_loader(
    *,
    with_classnames: bool = False,
    reference: str,
    model: nn.Module,
    build_cfg: Any,
    batch_size: int,
    num_workers: int,
    val_fraction: float,
    seed: int,
    log: Callable[[str], None],
):
    """A loader of reference images, built without demanding a label space.

    The regularizers' own helper goes through ``build_vision_loaders`` with its
    defaults, which require an ``image``/``label`` column pair and a ClassLabel
    feature to read class names from. Webdataset mirrors use ``jpg``/``cls``
    with plain integer labels and fail that check.

    The reference statistics are label-free by construction -- they
    differentiate ``r^T f(x)`` for a random ``r`` -- so neither the label column
    nor the class names are ever read. The columns are therefore detected from
    the dataset features, and a single placeholder class name is passed so the
    extraction is skipped entirely rather than scanning rows to guess a class
    count that nothing will use.
    """

    from merge_and_rebase.data.vision_loaders import build_vision_loaders, load_hf_splits
    from merge_and_rebase.eval.datasets.vision8_14_20 import _vision_spec

    hf_path, hf_config, split_map = _vision_spec(reference)
    hf_ds = load_hf_splits(
        hf_path, config=hf_config,
        requested_splits=tuple(dict.fromkeys(split_map.values())),
    )
    columns = set()
    for split in hf_ds.values():
        columns |= set(split.features)
    image_key = next((name for name in _IMAGE_COLUMNS if name in columns), None)
    label_key = next((name for name in _LABEL_COLUMNS if name in columns), None)
    if image_key is None:
        raise RuntimeError(
            f"{reference} ({hf_path}) exposes no recognisable image column; "
            f"found {sorted(columns)}"
        )
    if label_key is None:
        # build_vision_loaders needs a column name to hand to its collate; any
        # present column works because the value is never read.
        label_key = next(iter(sorted(columns - {image_key})), image_key)
    log(f"reference {reference}: columns image={image_key!r} label={label_key!r}")

    # Reuse the preprocessing of the model already on the GPU when it exposes
    # it, rather than loading a second copy of CLIP just for a transform.
    owner = getattr(model, "module", model)
    classifier = getattr(owner, "clip_model", None)
    preprocess = getattr(classifier, "preprocess", None)
    if preprocess is None:
        from merge_and_rebase.models.openclip_classifier import OpenClipClassifier

        preprocess = OpenClipClassifier.build(build_cfg).preprocess

    loaders = build_vision_loaders(
        hf_ds=hf_ds,
        hf_path=hf_path,
        preprocess=preprocess,
        ft_epochs=1,
        split_map=split_map,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        val_fraction=val_fraction,
        seed=seed,
        image_key=image_key,
        label_key=label_key,
        classnames_override=None if with_classnames else ("generic",),
        strict_classnames=False,
    )
    return loaders if with_classnames else loaders.train


def _bases(
    *,
    model: nn.Module,
    matrices: list[tuple[str, nn.Parameter]],
    settings: dict[str, Any],
    task: str | None,
    loaders: Any | None,
    build_cfg: Any | None,
    batch_size: int,
    num_workers: int,
    val_fraction: float,
    seed: int,
    out_dir: Path | str | None,
    device: torch.device,
    log: Callable[[str], None],
) -> dict[str, dict[str, torch.Tensor | None]]:
    """Load the cached bases, or compute them from gradient statistics."""

    model_name = getattr(build_cfg, "model_name", "model")
    pretrained = getattr(build_cfg, "pretrained", "pretrained")
    cache_root = Path(
        settings["cache_dir"]
        if settings["cache_dir"]
        else (Path(out_dir) if out_dir else Path("."))
    )
    if not settings["cache_dir"]:
        cache_root = cache_root / "subspace_bases"
    path = cache_root / sb.cache_key(
        model_name=str(model_name),
        pretrained=str(pretrained),
        task=str(task),
        k=settings["k"],
        delta=settings["delta"],
        one_sided=settings["one_sided"],
        no_reference=settings["no_reference"],
        no_task=settings["no_task"],
        input_statistic=settings["input_statistic"],
        output_statistic=settings["output_statistic"],
        reference_objective=settings["reference_objective"],
        batches=settings["batches"],
        reference_datasets=settings["reference_datasets"],
        seed=seed,
    )
    if settings["random_bases"]:
        # Before the cache: these bases are free to make, and keying them off
        # the same file as the solved ones would be one rename away from
        # silently reading the wrong arm.
        # Per task, not one draw shared by every expert. The solved bases are
        # per task, so sharing would change the structure as well as the
        # criterion: all experts would sit in one subspace, overlap 1.0, and
        # the arm would answer whether a single common subspace suffices
        # rather than whether the criterion earns its cost.
        offset = zlib.crc32(str(task).encode()) % 1_000_003
        generator = torch.Generator().manual_seed(seed + 977 + offset)
        log(f"random_bases ablation: Haar-random orthonormal bases per task, "
            f"k={settings['k']}, seed offset {offset}, no gradient statistics computed")
        bases: dict[str, dict[str, torch.Tensor | None]] = {}
        for name, param in matrices:
            rows, columns = int(param.shape[0]), int(param.shape[1])
            rank = sb.rank_for((rows, columns), settings["k"], settings["one_sided"])
            entry: dict[str, torch.Tensor | None] = {
                "basis": torch.linalg.qr(
                    torch.randn(columns, rank, generator=generator)
                )[0].to(device=device, dtype=torch.float32)
            }
            entry["output_basis"] = (
                None
                if settings["one_sided"]
                else torch.linalg.qr(
                    torch.randn(rows, rank, generator=generator)
                )[0].to(device=device, dtype=torch.float32)
            )
            bases[name] = entry
        return bases

    if not settings["rebuild"]:
        cached = sb.load_cached(path, matrices)
        if cached is not None:
            log(f"bases loaded from {path}")
            return cached

    if loaders is None or getattr(loaders, "train", None) is None:
        raise RuntimeError(
            "the subspace strategy needs the task train loader to compute its "
            "bases; train_vision must pass loaders= into Strategy.configure()"
        )

    # Gradients are needed on the eligible matrices and nowhere else.
    for _, param in model.named_parameters():
        param.requires_grad_(False)
    for _, param in matrices:
        param.requires_grad_(True)

    task_inputs: dict[str, torch.Tensor] = {}
    task_outputs: dict[str, torch.Tensor] = {}
    # Zero for the arms that read no task data, and recorded as such in the
    # report: `reference_only` returns before the report is built, `no_task`
    # falls through to it.
    seen = 0
    if settings["reference_only"]:
        log("reference_only: the task statistics are not collected")
    elif settings["no_task"]:
        # A_j = I. `top_directions` whitens as R^-1 P R^-T, which with P = I is
        # exactly C_g^-1, so its descending top-k are the bottom-k of C_g -- no
        # separate code path, and delta stops being cosmetic: it floors the
        # spectrum at delta * tr(A_g)/n and is what keeps C_g^-1 conditioned.
        log("no_task: A_j = I, selecting the bottom-k directions of the reference Gram")
        task_inputs = {
            name: torch.eye(param.shape[1], device=device) for name, param in matrices
        }
        task_outputs = {
            name: torch.eye(param.shape[0], device=device) for name, param in matrices
        }
    else:
        log(f"task gradients: {settings['batches']} batches")
        task_inputs, task_outputs, seen = sb.accumulate_grams(
            model=model,
            matrices=matrices,
            loader=loaders.train,
            batches=settings["batches"],
            kind="task",
            device=device,
            log=log,
            input_statistic=settings["input_statistic"],
            output_statistic=settings["output_statistic"],
        )
    dead = [] if (settings["reference_only"] or settings["no_task"]) else [
        name for name, _ in matrices if float(torch.diagonal(task_inputs[name]).sum()) <= 0
    ]
    if dead:
        # The eigenvectors of a zero matrix are arbitrary, so the basis would be
        # meaningless and training would silently run in a random subspace.
        raise RuntimeError(
            f"{len(dead)} matrix/matrices received no gradient from the task loss: "
            f"{dead[:8]}. Check that they are on the forward path."
        )

    reference_batches = settings["reference_batches"] or settings["batches"]
    if settings["no_reference"]:
        log("no_reference: the denominator is the identity")
        reference_inputs = {
            name: torch.eye(param.shape[1], device=device) for name, param in matrices
        }
        reference_outputs = {
            name: torch.eye(param.shape[0], device=device) for name, param in matrices
        }
    else:
        reference_inputs = {
            name: torch.zeros(param.shape[1], param.shape[1], device=device)
            for name, param in matrices
        }
        reference_outputs = {
            name: torch.zeros(param.shape[0], param.shape[0], device=device)
            for name, param in matrices
        }
        if build_cfg is None:
            raise RuntimeError(
                "the subspace strategy needs build_cfg to construct its reference "
                "loader; train_vision must pass build_cfg= into Strategy.configure()"
            )
        labelled = settings["reference_objective"] == "labels"
        for index, reference in enumerate(settings["reference_datasets"]):
            log(f"reference gradients on {reference}: {reference_batches} batches "
                f"({'cross entropy on its own labels' if labelled else 'random output probe'})")
            built = _reference_loader(
                with_classnames=labelled,
                reference=reference,
                model=model,
                build_cfg=build_cfg,
                batch_size=batch_size,
                num_workers=num_workers,
                val_fraction=val_fraction,
                seed=seed,
                log=log,
            )
            reference_loader = built.train if labelled else built

            saved_head = saved_fingerprint = None
            if labelled:
                # Cross entropy needs a head over the reference's label space,
                # and the model is carrying the task's. Swap, and put the task
                # head back afterwards: everything downstream, the training
                # itself included, expects it.
                from merge_and_rebase.data.templates import get_templates

                classifier = getattr(getattr(model, "module", model), "clip_model", None)
                if classifier is None:
                    raise RuntimeError(
                        "reference_objective='labels' needs model.clip_model to build a head "
                        "over the reference label space"
                    )
                saved_head = classifier._zs_text_features.detach().clone()
                saved_fingerprint = classifier._zs_text_fingerprint
                reference_cfg = replace(build_cfg, prompt_templates=get_templates(reference))
                log(f"reference head: {len(built.classnames)} classes from {reference}")
                classifier.build_zeroshot_text_features(list(built.classnames), reference_cfg)

            generator = torch.Generator(device=device).manual_seed(seed + 1 + index)
            # The loader comes from the reference context, but the gradients are
            # taken through THIS model: a fresh classifier would give the right
            # images and the wrong parameters.
            try:
                partial_inputs, partial_outputs, _ = sb.accumulate_grams(
                    model=model,
                    matrices=matrices,
                    loader=reference_loader,
                    batches=reference_batches,
                    kind="task" if labelled else "reference",
                    device=device,
                    generator=generator,
                    log=log,
                    input_statistic=settings["input_statistic"],
                    output_statistic=settings["output_statistic"],
                )
            finally:
                if saved_head is not None:
                    classifier._zs_text_features = saved_head
                    classifier._zs_text_fingerprint = saved_fingerprint
            for name, _ in matrices:
                reference_inputs[name] += partial_inputs[name]
                reference_outputs[name] += partial_outputs[name]
        count = max(len(settings["reference_datasets"]), 1)
        for name, _ in matrices:
            reference_inputs[name] /= count
            reference_outputs[name] /= count

    if settings["reference_only"]:
        offset = zlib.crc32(str(task).encode()) % 1_000_003
        generator = torch.Generator().manual_seed(seed + 613 + offset)
        log(f"reference_only: drawing {settings['k']} directions per side in the "
            f"reference metric, seed offset {offset}")
        bases = {}
        for name, param in matrices:
            rank = sb.rank_for((int(param.shape[0]), int(param.shape[1])),
                               settings["k"], settings["one_sided"])
            entry: dict[str, torch.Tensor | None] = {
                "basis": sb.random_in_reference_metric(
                    reference_inputs[name], rank, settings["delta"], generator
                ).to(device=device)
            }
            entry["output_basis"] = (
                None
                if settings["one_sided"]
                else sb.random_in_reference_metric(
                    reference_outputs[name], rank, settings["delta"], generator
                ).to(device=device)
            )
            bases[name] = entry
        return bases

    log("solving the eigenproblems (fp64, on CPU)")
    bases, report, spectra = sb.solve_bases(
        matrices=matrices,
        task_inputs=task_inputs,
        task_outputs=task_outputs,
        reference_inputs=reference_inputs,
        reference_outputs=reference_outputs,
        k=settings["k"],
        delta=settings["delta"],
        one_sided=settings["one_sided"],
        seed=seed,
        no_reference=settings["no_reference"],
        log=log,
        save_spectrum=settings["save_spectrum"],
    )
    sb.save_cached(
        path,
        bases=bases,
        report=report,
        spectra=spectra,
        meta={
            "task": task,
            "model_name": str(model_name),
            "pretrained": str(pretrained),
            "k": settings["k"],
            "delta": settings["delta"],
            "one_sided": settings["one_sided"],
            "no_reference": settings["no_reference"],
            "task_batches": seen,
            "reference_batches": 0 if settings["no_reference"] else reference_batches,
            "reference_datasets": list(settings["reference_datasets"]),
            "batch_size": batch_size,
            "seed": seed,
            "matrices": [name for name, _ in matrices],
        },
    )
    log(f"bases saved to {path}")
    del task_inputs, task_outputs, reference_inputs, reference_outputs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return bases


register(SubspaceFinetune())
