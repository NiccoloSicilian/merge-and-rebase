"""DELLA: magnitude-based sampling, sign election, then fusion.

DELLA (Deep et al., 2024) differs from TIES in how it prunes. TIES keeps a
fixed top-|x| fraction per row; DELLA samples, with a keep probability that
rises with an entry's magnitude RANK inside its row, and rescales the
survivors so the expectation is preserved. Election and fusion are TIES', and
are reused from it rather than rewritten.

The probability window follows the reference implementation: within a row the
smallest magnitude is kept with probability ``density - epsilon`` and the
largest with ``density + epsilon``, linear in the normalised rank.

Two deliberate differences from mergekit's version, both recorded because they
change results rather than only style:

* ``clamp_probs`` saturates the window at [0, 1] instead of refusing settings
  where ``density +/- epsilon`` leaves the unit interval. mergekit raises; a
  published setting of density 0.9 with a 0.14 window needs saturation to run
  at all, so refusing would make that configuration unreachable.
* ranking flattens everything after the first dimension, so a convolution is
  ranked per output filter. mergekit sorts along dimension 1 alone, which for
  a 4-D kernel ranks across input channels only -- not what "per row" means.

Work is done one key at a time: the whole point of magnitude ranking is that
it happens inside a weight matrix, so there is no flattened bank to build, and
the peak cost is one key across tasks rather than the entire model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from ..base import TensorDict
from ..registry import register
from ..task_vectors import TaskVector
from ._common import DirectionMerge, default_weights, get_method_params
from .ties_merge import TIESMerge


@dataclass(frozen=True)
class DELLAMerge(DirectionMerge):
    """``density`` keeps that fraction on average; ``epsilon`` is the window
    half-width; ``merging_type`` is TIES' (``mean`` by default)."""

    name: str = "della_merge"

    @staticmethod
    def _magprune(
        t: torch.Tensor, *, density: float, epsilon: float, clamp: bool,
        rescale: bool, generator: torch.Generator | None,
    ) -> torch.Tensor:
        if density >= 1.0:
            return t
        if density <= 0.0:
            return torch.zeros_like(t)

        shape = t.shape
        x = t.reshape(1, -1) if t.ndim < 2 else t.reshape(shape[0], -1)

        ranks = x.abs().argsort(dim=1).argsort(dim=1).to(torch.float32)
        span = ranks.amax(dim=1, keepdim=True) - ranks.amin(dim=1, keepdim=True)
        # A row of one element has no spread: put it at the window's centre.
        norm = torch.where(span > 0, ranks / span.clamp(min=1), torch.full_like(ranks, 0.5))

        probs = (density - epsilon) + norm * (2.0 * epsilon)
        if clamp:
            probs = probs.clamp(1e-6, 1.0)
        elif float(probs.min()) <= 0.0 or float(probs.max()) >= 1.0:
            raise ValueError(
                f"density {density} with epsilon {epsilon} leaves (0, 1); "
                "set clamp_probs=true to saturate instead"
            )

        mask = torch.bernoulli(probs, generator=generator)
        kept = x * mask
        if rescale:
            # Elementwise, not by a shared factor: each entry had its own keep
            # probability, so only 1/p_i leaves E[kept] equal to the original.
            kept = kept / probs
        return kept.reshape(shape)

    def prepare(
        self,
        *,
        base: TensorDict,
        tuned: Sequence[TensorDict],
        weights: Sequence[float] | None = None,
        strict: bool = False,
        **kwargs,
    ) -> tuple[TensorDict, TensorDict]:
        p = get_method_params(kwargs)
        if "density" in p:
            density = float(p["density"])
        elif "drop_rate" in p:
            density = 1.0 - float(p["drop_rate"])
        else:
            density = 0.9
        epsilon = float(p.get("epsilon", p.get("window", 0.14)))
        merging_type = str(p.get("merging_type", "mean"))
        clamp = bool(p.get("clamp_probs", True))
        rescale = bool(p.get("rescale", True))
        seed = p.get("seed", None)

        if not 0.0 <= epsilon:
            raise ValueError("epsilon must not be negative")

        generator = None
        if seed is not None:
            generator = torch.Generator()
            generator.manual_seed(int(seed))

        w = default_weights(len(tuned), weights)
        deltas = [TaskVector.from_checkpoints(base, t, strict=strict).delta for t in tuned]
        keys = TaskVector.common_keys(base, deltas)

        direction: TensorDict = {}
        for key in keys:
            stack = torch.stack([
                self._magprune(
                    d[key].to(torch.float32), density=density, epsilon=epsilon,
                    clamp=clamp, rescale=rescale, generator=generator,
                ).reshape(-1)
                for d in deltas
            ])
            sign = TIESMerge._resolve_sign(stack)
            merged = TIESMerge._disjoint_merge(stack, sign, w=w, merge=merging_type)
            direction[key] = merged.reshape(base[key].shape).to(base[key].dtype)
        return base, direction


register(DELLAMerge())
