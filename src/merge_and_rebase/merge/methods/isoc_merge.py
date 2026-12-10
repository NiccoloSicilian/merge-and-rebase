from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from tqdm import tqdm

from ..base import TensorDict
from ..registry import register
from ..task_vectors import TaskVector
from ._common import DirectionMerge, default_weights, get_method_params


@dataclass(frozen=True)
class IsoCMerge(DirectionMerge):
    """Merge matrix deltas after replacing their singular spectrum with its mean.

    The method operates on compatible two-dimensional floating-point tensors.
    Set ``vector_1d_merge`` to ``"average"`` to include one-dimensional task
    deltas; otherwise they remain unchanged from the base model.
    """

    name: str = "isoc_merge"

    def prepare(
        self,
        *,
        base: TensorDict,
        tuned: Sequence[TensorDict],
        weights: Sequence[float] | None = None,
        strict: bool = False,
        **kwargs,
    ) -> tuple[TensorDict, TensorDict]:
        w = default_weights(len(tuned), weights)
        method_params = get_method_params(kwargs)
        vector_1d_merge = str(method_params.get("vector_1d_merge", "zero")).strip().lower()
        # Truncate the summed delta to its leading `rank` directions before
        # flattening the spectrum. Isotropisation raises every singular value
        # to the mean, so on a decaying spectrum it inflates a long tail of
        # directions that carried almost nothing; dropping them first confines
        # the operation to the part that does. None keeps every direction,
        # which is the published Iso-C.
        rank = method_params.get("rank", None)
        if isinstance(rank, str):
            if rank.strip().lower() != "effective":
                raise ValueError(
                    "isoc_merge method_params['rank'] must be a positive integer "
                    "or the string 'effective'"
                )
            rank = "effective"
        elif rank is not None:
            rank = int(rank)
            if rank < 1:
                raise ValueError("isoc_merge method_params['rank'] must be positive")
        if vector_1d_merge not in {"zero", "average"}:
            raise ValueError("isoc_merge method_params['vector_1d_merge'] must be 'zero' or 'average'.")

        tvs = [TaskVector.from_checkpoints(base, t, strict=strict) for t in tuned]

        deltas = [tv.delta for tv in tvs]
        keys = TaskVector.common_keys(base, deltas)

        chosen: list[int] = []
        direction: TensorDict = {}
        for k in tqdm(keys, desc=f"Computing ISO-C directions - SVD Precision {torch.float64}"):
            b = base[k]
            if b.ndim == 2 and "text_projection" not in k:
                value, used = self._isoc_delta([d[k] for d in deltas], w=w, rank=rank)
                chosen.append(used)
                direction[k] = value.to(dtype=b.dtype, device=b.device)
            elif b.ndim == 1 and vector_1d_merge == "average":
                denom = float(w.sum().clamp_min(1e-12).item())
                acc = torch.zeros_like(b)
                for wi, d in zip(w, deltas, strict=True):
                    acc = acc + float(wi) * d[k].to(dtype=acc.dtype, device=acc.device)
                direction[k] = (acc / denom).to(dtype=b.dtype, device=b.device)
            else:
                direction[k] = torch.zeros_like(b)
        if chosen:
            o = sorted(chosen)
            print(f"ISO-C truncation rank over {len(o)} matrices: "
                  f"min {o[0]}, median {o[len(o) // 2]}, max {o[-1]}")
        return base, direction

    @staticmethod
    def _isoc_delta(
        mats: list[torch.Tensor], w: torch.Tensor, rank: int | str | None = None
    ) -> tuple[torch.Tensor, int]:
        weighted = [float(wi) * m for wi, m in zip(w, mats, strict=False)]
        return IsoCMerge._isotropize(sum(weighted), rank=rank)

    @staticmethod
    def _isotropize(
        mat: torch.Tensor, rank: int | str | None = None
    ) -> tuple[torch.Tensor, int]:
        u, s, v = torch.linalg.svd(mat.to(torch.float64), full_matrices=False)
        if s.numel() == 0 or float(s.max()) <= 0.0:
            # Every expert left this tensor at the base value, so the summed
            # delta is exactly zero: there is no spectrum to flatten, and the
            # participation ratio below would be 0/0. Happens on the 2-D
            # tensors the training set excludes, such as the positional
            # embedding.
            return torch.zeros_like(mat), 0
        if rank == "effective":
            # Participation ratio of the squared spectrum: how many directions
            # actually carry the summed update, rather than a budget fixed in
            # advance. It equals the full rank for a flat spectrum and falls
            # towards 1 when one direction dominates -- the regime where
            # isotropisation does the most damage.
            energy = s.pow(2)
            rank = int(round(float(energy.sum() ** 2 / energy.pow(2).sum())))
            rank = max(1, min(rank, int(s.numel())))
        if rank is not None and rank < s.numel():
            # The mean is taken over the kept values only: averaging in the
            # discarded tail would drag it down and shrink what survives.
            u, s, v = u[:, :rank], s[:rank], v[:rank, :]
        s_iso = torch.ones_like(s) * s.mean()
        return (u @ torch.diag(s_iso) @ v).type_as(mat), int(s.numel())


register(IsoCMerge())
