"""MergOPT: a merge-aware optimizer.

Reference: Yang, Yang, Wang, Tang, Guo, Cao and Shen, *MergOPT: A Merge-Aware
Optimizer for Robust Model Merging*, ICLR 2026
(https://openreview.net/forum?id=C21rz8mo65), official implementation at
https://github.com/Yangqun123456/MergOPT.

Merging an expert back into a pool is, from that expert's point of view, an
additive shift of its own weights. Under task arithmetic the merge of ``k``
experts is

    theta_merged = theta_0 + alpha * sum_j tau_j,

and the expert being fine-tuned sits at ``theta_i = theta_0 + tau_i``, so the
shift it actually suffers is

    theta_merged - theta_i = (alpha - 1) * tau_i + alpha * sum_{j != i} tau_j.

Treating the task vectors as draws of one random variable ``z`` collapses that
to ``(k * alpha - 1) * z``: a single scalar, set by how many experts are merged
and at what coefficient, times a draw from the distribution of task-vector
entries. MergOPT turns this into the inner maximisation of a distributionally
robust objective. Entries of ``z`` are modelled as Laplace, which is the shape
fine-tuning updates actually take -- sharply peaked at zero with heavy tails --
and ``k`` and ``alpha`` are resampled every step from the feasible region the
paper derives, so training sees a spread of merge scenarios rather than one.

Mechanically this is SAM's two-point scheme with the ascent step replaced by a
merge-offset draw: perturb the weights, take the gradient there, then apply the
update at the clean weights. Because the draw does not depend on the gradient,
the perturbation can be applied *before* the forward pass instead of between two
of them, which is what :meth:`perturb` and :meth:`step` do here and what keeps
the cost at one forward/backward per step rather than two.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import torch
import torch.nn as nn
from torch import optim

DEFAULT_ALPHA_SET: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
DEFAULT_MU = 0.0
DEFAULT_B = 5e-4
DEFAULT_K_MAX = 7


class MergOPT(optim.Optimizer):
    """Wrap ``base_optimizer`` so its gradients come from a merge-shifted point.

    The wrapper owns no parameter state of its own: ``param_groups`` and
    ``state`` are the base optimizer's own objects, not copies, so an LR
    scheduler writing ``group["lr"]`` here reaches the optimizer that consumes
    it. Driving it takes two calls per update step, around the backward pass::

        opt.perturb()                 # before the first forward of the window
        loss.backward()               # possibly several times, accumulating
        opt.step()                    # restores the clean weights, then steps

    :meth:`step` also accepts a ``closure``, in which case it runs the whole
    cycle itself and :meth:`perturb` must not have been called.

    Holding the clean weights costs one extra copy of the trainable parameters
    for as long as a perturbation is pending.

    Args:
        params: Parameters to optimize. Consumed once, to build the base
            optimizer.
        base_optimizer: Factory called with the materialized parameter list; it
            must return the optimizer that performs the actual update.
        mu: Location of the Laplace distribution the merge offset is drawn from.
        b: Scale of that Laplace distribution. This is the one parameter worth
            tuning: it is the magnitude of a typical task-vector entry, so it
            does not transfer across backbones or learning rates.
        k_max: Largest number of experts to simulate merging. ``k`` is drawn
            uniformly from ``1..k_max`` each step.
        alpha_set: Merging coefficients to draw from, uniformly, each step.
        seed: Seeds a private generator per device, so the perturbation does not
            consume the global RNG stream and leave data order depending on
            whether MergOPT is enabled. ``None`` uses the global stream.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        base_optimizer: Callable[[list[nn.Parameter]], optim.Optimizer],
        *,
        mu: float = DEFAULT_MU,
        b: float = DEFAULT_B,
        k_max: int = DEFAULT_K_MAX,
        alpha_set: Sequence[float] = DEFAULT_ALPHA_SET,
        seed: int | None = None,
    ) -> None:
        if float(b) < 0.0:
            raise ValueError(f"MergOPT b must be >= 0, got {b}.")
        if int(k_max) < 1:
            raise ValueError(f"MergOPT k_max must be >= 1, got {k_max}.")
        alpha_set = tuple(float(a) for a in alpha_set)
        if not alpha_set:
            raise ValueError("MergOPT alpha_set must not be empty.")

        materialized = list(params)
        if not materialized:
            raise ValueError("MergOPT received zero parameters.")
        self.base_optimizer = base_optimizer(materialized)
        if not isinstance(self.base_optimizer, optim.Optimizer):
            raise TypeError(
                f"MergOPT base_optimizer must return a torch.optim.Optimizer, got {type(self.base_optimizer).__name__}."
            )

        # Alias rather than call super().__init__: the base optimizer already
        # grouped these parameters, and a second grouping would be a silent fork
        # that schedulers and `state_dict` would then disagree about.
        self.param_groups = self.base_optimizer.param_groups
        self.state = self.base_optimizer.state
        self.defaults = dict(self.base_optimizer.defaults)
        self.defaults.update(mergopt_mu=float(mu), mergopt_b=float(b), mergopt_k_max=int(k_max))
        for group in self.param_groups:
            group.setdefault("mergopt_mu", float(mu))
            group.setdefault("mergopt_b", float(b))
            group.setdefault("mergopt_k_max", int(k_max))

        self.alpha_set = alpha_set
        self._seed = None if seed is None else int(seed)
        self._generators: dict[tuple[str, int], torch.Generator] = {}
        self._clean: dict[nn.Parameter, torch.Tensor] = {}
        self._coefficients: tuple[float, ...] = ()
        #: How many offsets have actually been drawn. A training loop that
        #: never calls `perturb` runs the base optimizer and nothing else,
        #: which is indistinguishable from the method working badly unless
        #: somebody counts.
        self.perturbations = 0
        self.displaced = 0.0

    @property
    def perturbed(self) -> bool:
        """Whether a merge offset is currently applied to the parameters."""

        return bool(self._clean)

    @property
    def last_coefficients(self) -> tuple[float, ...]:
        """``k * alpha - 1`` from the most recent draw, one entry per group."""

        return self._coefficients

    def _generator(self, device: torch.device) -> torch.Generator | None:
        if self._seed is None:
            return None
        key = (device.type, -1 if device.index is None else int(device.index))
        generator = self._generators.get(key)
        if generator is None:
            generator = torch.Generator(device=device)
            # Offset by the device index so data-parallel replicas do not all
            # draw the same offset.
            generator.manual_seed(self._seed + 1 + key[1])
            self._generators[key] = generator
        return generator

    def _sample_laplace(self, param: nn.Parameter, *, mu: float, b: float) -> torch.Tensor:
        # Low-precision parameters would quantize the draw to a handful of
        # values, so sample in fp32 and cast on the way out.
        dtype = param.dtype if param.dtype in (torch.float32, torch.float64) else torch.float32
        u = torch.rand(
            param.shape,
            device=param.device,
            dtype=dtype,
            generator=self._generator(param.device),
        )
        centered = u.sub_(0.5)
        sign = torch.sign(centered)
        # |2(u - 0.5)| reaches 1 when torch.rand returns exactly 0, where log1p
        # would be -inf; clamping below 1 keeps the tail finite.
        magnitude = centered.abs_().mul_(2.0).clamp_(max=1.0 - torch.finfo(dtype).eps)
        return sign.mul_(torch.log1p(magnitude.neg_()).neg_()).mul_(b).add_(mu)

    @torch.no_grad()
    def perturb(self) -> tuple[float, ...]:
        """Shift the parameters by one merge offset, keeping the clean copy.

        Returns the per-group coefficient ``k * alpha - 1`` that was drawn.
        """

        if self.perturbed:
            raise RuntimeError(
                "MergOPT.perturb() called while a perturbation is already pending; step() or restore() must run first."
            )

        choice_generator = None if self._seed is None else self._generator(torch.device("cpu"))
        coefficients: list[float] = []
        for group in self.param_groups:
            mu = float(group["mergopt_mu"])
            b = float(group["mergopt_b"])
            k_max = int(group["mergopt_k_max"])
            # Drawn with the exact support of each variable rather than one
            # range reused modulo two sizes, which would weight the low indices.
            alpha_index = int(torch.randint(0, len(self.alpha_set), (1,), generator=choice_generator))
            task_count = int(torch.randint(1, k_max + 1, (1,), generator=choice_generator))
            alpha = self.alpha_set[alpha_index]
            coefficient = task_count * alpha - 1.0
            coefficients.append(coefficient)
            if coefficient == 0.0 or b == 0.0:
                continue
            for param in group["params"]:
                if not param.requires_grad:
                    continue
                self._clean[param] = param.detach().clone()
                offset = self._sample_laplace(param, mu=mu, b=b)
                param.add_(offset.mul_(coefficient).to(param.dtype))

        self._coefficients = tuple(coefficients)
        self.perturbations += 1
        if self._clean:
            self.displaced = float(
                sum((p.detach() - clean).double().pow(2).sum() for p, clean in self._clean.items()) ** 0.5
            )
        return self._coefficients

    @torch.no_grad()
    def restore(self) -> None:
        """Put the clean weights back. A no-op when nothing is pending."""

        for param, clean in self._clean.items():
            param.copy_(clean)
        self._clean.clear()

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None):  # type: ignore[override]
        """Restore the clean weights, then let the base optimizer update them.

        The gradients sitting on the parameters are the ones this optimizer
        wants: whoever ran the backward pass did so with :meth:`perturb` in
        effect. With a ``closure``, this call owns the full cycle instead and
        returns the loss evaluated at the perturbed point.
        """

        loss = None
        if closure is not None:
            if self.perturbed:
                raise RuntimeError(
                    "MergOPT.step(closure) runs its own perturb/restore cycle; do not call perturb() beforehand."
                )
            self.perturb()
            with torch.enable_grad():
                loss = closure()
        self.restore()
        self.base_optimizer.step()
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:  # type: ignore[override]
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict:  # type: ignore[override]
        state = self.base_optimizer.state_dict()
        state["mergopt"] = {
            "alpha_set": list(self.alpha_set),
            "seed": self._seed,
        }
        return state

    def load_state_dict(self, state_dict: dict) -> None:  # type: ignore[override]
        state_dict = dict(state_dict)
        mergopt_state = state_dict.pop("mergopt", None)
        self.base_optimizer.load_state_dict(state_dict)
        self.param_groups = self.base_optimizer.param_groups
        self.state = self.base_optimizer.state
        if isinstance(mergopt_state, dict) and mergopt_state.get("alpha_set"):
            self.alpha_set = tuple(float(a) for a in mergopt_state["alpha_set"])

    def __repr__(self) -> str:
        group = self.param_groups[0] if self.param_groups else {}
        return (
            f"MergOPT(base={type(self.base_optimizer).__name__}, "
            f"mu={group.get('mergopt_mu', DEFAULT_MU)}, b={group.get('mergopt_b', DEFAULT_B)}, "
            f"k_max={group.get('mergopt_k_max', DEFAULT_K_MAX)}, alpha_set={list(self.alpha_set)})"
        )


def assert_merge_aware_optimizers_ran(
    optimizers: Iterable[optim.Optimizer], *, context: str = ""
) -> None:
    """Fail if a merge-aware optimizer was built but never perturbed.

    The failure mode this exists for is silent: the offset is what makes the method the method, so
    a loop that never draws one trains with the base optimizer and produces a run that is
    indistinguishable from plain fine-tuning except by its name. That is a wrong number in a table,
    not a crash, so it has to be checked rather than hoped for.
    """

    for optimizer in optimizers:
        if isinstance(optimizer, MergOPT) and optimizer.perturbations == 0:
            raise RuntimeError(
                f"MergOPT was constructed but perturb() was never called{context}. "
                "The training loop is running the base optimizer alone, so the run would be "
                "plain fine-tuning under another name. The loop must call "
                "perturb_merge_aware_optimizers() before each accumulation window."
            )


def perturb_merge_aware_optimizers(optimizers: Iterable[optim.Optimizer]) -> None:
    """Draw a merge offset on every :class:`MergOPT` in ``optimizers``.

    Call once per update step, before the first forward pass of the gradient
    accumulation window. Optimizers that are not merge-aware are skipped, so
    training loops can call this unconditionally.
    """

    for optimizer in optimizers:
        if isinstance(optimizer, MergOPT) and not optimizer.perturbed:
            optimizer.perturb()


def restore_merge_aware_optimizers(optimizers: Iterable[optim.Optimizer]) -> None:
    """Drop any pending merge offset without stepping.

    :meth:`MergOPT.step` already restores, so this is for the paths that leave a
    window unfinished -- early stopping, an exception, evaluating between epochs
    -- where perturbed weights would otherwise be read as if they were trained.
    """

    for optimizer in optimizers:
        if isinstance(optimizer, MergOPT):
            optimizer.restore()
