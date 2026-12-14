from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any, Protocol, runtime_checkable

import torch
import torch.nn as nn
import torch.optim as optim

from merge_and_rebase.finetune.optimizers import (
    DEFAULT_ALPHA_SET,
    DEFAULT_B,
    DEFAULT_K_MAX,
    DEFAULT_MU,
    MergOPT,
)

#: Optimizers that wrap another optimizer, so ``train.optimizer.base`` applies.
WRAPPER_OPTIMIZERS = frozenset({"mergopt"})


def build_optimizer(
    params: Iterable[nn.Parameter],
    opt: str,
    lr: float,
    weight_decay: float,
    optimizer_cfg: Mapping[str, Any] | None = None,
) -> optim.Optimizer:
    """Build the optimizer named by ``opt``.

    ``optimizer_cfg`` is the whole ``train.optimizer`` block. Only the wrapper
    optimizers read anything out of it beyond the name; the plain ones take
    ``lr`` and ``weight_decay`` and nothing else, as before.
    """

    opt_name = opt.lower()
    if opt_name == "sgd":
        return optim.SGD(params, lr=lr, weight_decay=weight_decay, momentum=0.9)
    if opt_name == "adam":
        return optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if opt_name == "adamw":
        return optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if opt_name == "muon":
        muon_cls = getattr(optim, "Muon", None)
        if muon_cls is None:
            raise ValueError("Optimizer 'muon' is not available in this torch build.")
        return muon_cls(params, lr=lr, weight_decay=weight_decay)
    if opt_name == "mergopt":
        return _build_mergopt(params, lr=lr, weight_decay=weight_decay, optimizer_cfg=optimizer_cfg)
    raise ValueError(f"Unknown optimizer: {opt}")


def _build_mergopt(
    params: Iterable[nn.Parameter],
    *,
    lr: float,
    weight_decay: float,
    optimizer_cfg: Mapping[str, Any] | None,
) -> MergOPT:
    cfg: Mapping[str, Any] = optimizer_cfg if isinstance(optimizer_cfg, Mapping) else {}
    base_name = str(cfg.get("base", "adamw")).strip().lower()
    if base_name in WRAPPER_OPTIMIZERS:
        raise ValueError(
            f"train.optimizer.base must be a plain optimizer, got '{base_name}'."
        )
    alpha_set = cfg.get("alpha_set", DEFAULT_ALPHA_SET)
    if isinstance(alpha_set, (str, bytes)) or not isinstance(alpha_set, Iterable):
        raise ValueError("train.optimizer.alpha_set must be a list of merging coefficients.")
    return MergOPT(
        params,
        lambda materialized: build_optimizer(materialized, base_name, lr, weight_decay),
        mu=float(cfg.get("mu", DEFAULT_MU)),
        b=float(cfg.get("b", DEFAULT_B)),
        k_max=int(cfg.get("k_max", DEFAULT_K_MAX)),
        alpha_set=tuple(float(a) for a in alpha_set),
        seed=None if cfg.get("seed", None) is None else int(cfg["seed"]),
    )


@runtime_checkable
class Strategy(Protocol):
    name: str

    def configure(
        self,
        *,
        model: nn.Module,
        lr: float,
        weight_decay: float,
        device: torch.device,
        **kwargs,
    ) -> tuple[optim.Optimizer, Callable[[int], None], dict[str, int]]:
        """
        Must:
          - set requires_grad appropriately
          - return optimizer, scheduler(step), and info dict
        """
