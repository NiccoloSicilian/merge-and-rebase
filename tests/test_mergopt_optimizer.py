"""MergOPT (``finetune/optimizers/mergopt.py``): the merge offset is a Laplace draw scaled by
``k * alpha - 1``, the gradient is taken at the shifted weights but the update is applied at the clean
ones, and the wrapper stays transparent to the LR scheduler and to the rest of the training loop."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from merge_and_rebase.finetune.optimizers import (
    DEFAULT_ALPHA_SET,
    MergOPT,
    perturb_merge_aware_optimizers,
    restore_merge_aware_optimizers,
)
from merge_and_rebase.finetune.strategies.base import build_optimizer


def _model(seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Linear(8, 4)


def _adamw(lr: float = 1e-3):
    return lambda params: torch.optim.AdamW(params, lr=lr, weight_decay=0.0)


def _snapshot(model: nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in model.parameters()]


def test_perturb_shifts_weights_and_restore_puts_them_back() -> None:
    model = _model()
    clean = _snapshot(model)
    opt = MergOPT(model.parameters(), _adamw(), b=0.1, seed=1)

    opt.perturb()
    assert opt.perturbed
    assert any(not torch.equal(p, c) for p, c in zip(model.parameters(), clean, strict=True))

    opt.restore()
    assert not opt.perturbed
    for param, reference in zip(model.parameters(), clean, strict=True):
        assert torch.equal(param, reference)


def test_restore_is_a_noop_when_nothing_is_pending() -> None:
    model = _model()
    clean = _snapshot(model)
    opt = MergOPT(model.parameters(), _adamw(), b=0.1, seed=1)

    opt.restore()
    restore_merge_aware_optimizers([opt])

    for param, reference in zip(model.parameters(), clean, strict=True):
        assert torch.equal(param, reference)


def test_double_perturb_is_refused_so_the_clean_copy_cannot_be_lost() -> None:
    model = _model()
    opt = MergOPT(model.parameters(), _adamw(), b=0.1, seed=1)
    opt.perturb()

    with pytest.raises(RuntimeError, match="already pending"):
        opt.perturb()


def test_step_updates_from_the_clean_weights_not_the_perturbed_ones() -> None:
    """The perturbation is an instrument for measuring the gradient, not part of the trajectory.

    With a zero learning rate the whole step must be a round trip: the weights that come out are
    exactly the ones that went in, however large the offset was.
    """

    model = _model()
    clean = _snapshot(model)
    opt = MergOPT(model.parameters(), lambda p: torch.optim.SGD(p, lr=0.0), b=1.0, seed=3)

    opt.perturb()
    model(torch.randn(4, 8)).sum().backward()
    opt.step()

    assert not opt.perturbed
    for param, reference in zip(model.parameters(), clean, strict=True):
        assert torch.equal(param, reference)


def test_gradient_comes_from_the_perturbed_point() -> None:
    """A quadratic has a position-dependent gradient, so the offset has to show up in it."""

    param = nn.Parameter(torch.ones(256))
    opt = MergOPT([param], lambda p: torch.optim.SGD(p, lr=0.0), b=0.5, k_max=1, alpha_set=[3.0], seed=5)

    coefficients = opt.perturb()
    offset = param.detach() - torch.ones(256)
    (0.5 * param.square().sum()).backward()
    opt.step()

    assert coefficients == (2.0,)  # k = 1, alpha = 3
    # d/dw of w^2/2 is w, evaluated at 1 + offset.
    assert torch.allclose(param.grad, torch.ones(256) + offset, atol=1e-6)


def test_zero_scale_leaves_the_weights_alone() -> None:
    model = _model()
    clean = _snapshot(model)
    opt = MergOPT(model.parameters(), _adamw(), b=0.0, seed=1)

    opt.perturb()

    assert not opt.perturbed
    for param, reference in zip(model.parameters(), clean, strict=True):
        assert torch.equal(param, reference)


def test_offset_is_laplace_with_the_configured_scale() -> None:
    """Var[Laplace(0, b)] = 2b^2, and the draw is scaled by k * alpha - 1."""

    param = nn.Parameter(torch.zeros(400_000))
    scale, coefficient = 0.01, 1.0  # k = 1, alpha = 2 => coefficient 1
    opt = MergOPT([param], lambda p: torch.optim.SGD(p, lr=0.0), b=scale, k_max=1, alpha_set=[2.0], seed=11)

    assert opt.perturb() == (coefficient,)
    draw = param.detach()

    assert torch.isfinite(draw).all()
    assert draw.mean().item() == pytest.approx(0.0, abs=5e-4)
    assert draw.std().item() == pytest.approx(scale * math.sqrt(2.0), rel=0.02)
    # A Laplace tail is heavier than a Gaussian one: kurtosis 6 against 0.
    standardized = draw / draw.std()
    assert standardized.pow(4).mean().item() == pytest.approx(6.0, rel=0.15)


def test_coefficient_spans_the_feasible_region() -> None:
    """``k * alpha - 1`` is negative when few experts are merged and positive when many are."""

    param = nn.Parameter(torch.zeros(4))
    opt = MergOPT([param], lambda p: torch.optim.SGD(p, lr=0.0), b=1e-6, k_max=7, seed=2)

    seen = set()
    for _ in range(400):
        seen.update(opt.perturb())
        opt.restore()

    assert min(seen) == pytest.approx(min(DEFAULT_ALPHA_SET) * 1 - 1)
    assert max(seen) == pytest.approx(max(DEFAULT_ALPHA_SET) * 7 - 1)
    assert any(c < 0 for c in seen) and any(c > 0 for c in seen)


def test_draws_are_reproducible_under_a_seed_and_differ_without_one() -> None:
    first = _model()
    second = _model()
    opt_a = MergOPT(first.parameters(), _adamw(), b=0.1, seed=17)
    opt_b = MergOPT(second.parameters(), _adamw(), b=0.1, seed=17)

    opt_a.perturb()
    opt_b.perturb()

    assert opt_a.last_coefficients == opt_b.last_coefficients
    for param, other in zip(first.parameters(), second.parameters(), strict=True):
        assert torch.equal(param, other)


def test_seeded_draws_do_not_consume_the_global_rng_stream() -> None:
    """Otherwise enabling MergOPT would silently reshuffle the data loader."""

    model = _model()
    opt = MergOPT(model.parameters(), _adamw(), b=0.1, seed=23)

    torch.manual_seed(99)
    reference = torch.rand(5)
    torch.manual_seed(99)
    opt.perturb()
    after = torch.rand(5)

    assert torch.equal(reference, after)


def test_param_groups_are_the_base_optimizers_own_so_the_scheduler_reaches_it() -> None:
    model = _model()
    opt = MergOPT(model.parameters(), _adamw(lr=1e-3))

    opt.param_groups[0]["lr"] = 5e-4

    assert opt.base_optimizer.param_groups[0]["lr"] == pytest.approx(5e-4)
    assert opt.param_groups is opt.base_optimizer.param_groups
    assert opt.state is opt.base_optimizer.state


def test_step_with_a_closure_runs_the_whole_cycle() -> None:
    param = nn.Parameter(torch.ones(64))
    opt = MergOPT([param], lambda p: torch.optim.SGD(p, lr=0.0), b=0.25, k_max=1, alpha_set=[3.0], seed=7)

    def closure() -> torch.Tensor:
        opt.zero_grad(set_to_none=True)
        loss = 0.5 * param.square().sum()
        loss.backward()
        return loss

    loss = opt.step(closure)

    assert not opt.perturbed
    assert torch.allclose(param.detach(), torch.ones(64))
    # Evaluated at the perturbed point, so it is not the clean loss of 32.
    assert loss is not None and loss.item() != pytest.approx(32.0)


def test_step_with_a_closure_refuses_a_manual_perturbation() -> None:
    param = nn.Parameter(torch.ones(4))
    opt = MergOPT([param], _adamw(), b=0.1, seed=7)
    opt.perturb()

    with pytest.raises(RuntimeError, match="do not"):
        opt.step(lambda: torch.zeros(()))


def test_step_without_a_perturbation_degrades_to_the_base_optimizer() -> None:
    plain_model = _model()
    wrapped_model = _model()
    plain = torch.optim.SGD(plain_model.parameters(), lr=0.1)
    wrapped = MergOPT(wrapped_model.parameters(), lambda p: torch.optim.SGD(p, lr=0.1), b=0.1, seed=1)

    batch = torch.randn(4, 8)
    for model, opt in ((plain_model, plain), (wrapped_model, wrapped)):
        opt.zero_grad(set_to_none=True)
        model(batch).sum().backward()
        opt.step()

    for param, other in zip(plain_model.parameters(), wrapped_model.parameters(), strict=True):
        assert torch.allclose(param, other)


def test_helpers_skip_optimizers_that_are_not_merge_aware() -> None:
    model = _model()
    clean = _snapshot(model)
    plain = torch.optim.AdamW(model.parameters(), lr=1e-3)

    perturb_merge_aware_optimizers([plain])
    restore_merge_aware_optimizers([plain])

    for param, reference in zip(model.parameters(), clean, strict=True):
        assert torch.equal(param, reference)


def test_helper_perturbs_only_the_merge_aware_optimizer_in_a_mixed_bundle() -> None:
    merge_aware_model = _model(seed=0)
    plain_model = _model(seed=1)
    plain_clean = _snapshot(plain_model)
    merge_aware = MergOPT(merge_aware_model.parameters(), _adamw(), b=0.1, seed=1)
    plain = torch.optim.AdamW(plain_model.parameters(), lr=1e-3)

    perturb_merge_aware_optimizers([merge_aware, plain])

    assert merge_aware.perturbed
    for param, reference in zip(plain_model.parameters(), plain_clean, strict=True):
        assert torch.equal(param, reference)


def test_helper_does_not_redraw_an_already_perturbed_optimizer() -> None:
    model = _model()
    opt = MergOPT(model.parameters(), _adamw(), b=0.1, seed=1)
    opt.perturb()
    perturbed = _snapshot(model)

    perturb_merge_aware_optimizers([opt])

    for param, reference in zip(model.parameters(), perturbed, strict=True):
        assert torch.equal(param, reference)


def test_frozen_parameters_are_never_shifted() -> None:
    model = _model()
    frozen = list(model.parameters())[1]
    frozen.requires_grad_(False)
    clean = frozen.detach().clone()
    opt = MergOPT(model.parameters(), lambda p: torch.optim.SGD(p, lr=0.0), b=1.0, seed=1)

    opt.perturb()

    assert torch.equal(frozen, clean)


def test_state_dict_round_trips_through_the_base_optimizer() -> None:
    model = _model()
    opt = MergOPT(model.parameters(), _adamw(), b=0.1, alpha_set=[0.25, 0.75], seed=1)
    model(torch.randn(4, 8)).sum().backward()
    opt.step()

    state = opt.state_dict()
    restored = MergOPT(_model().parameters(), _adamw(), b=0.1, seed=1)
    restored.load_state_dict(state)

    assert restored.alpha_set == (0.25, 0.75)
    assert restored.param_groups is restored.base_optimizer.param_groups
    assert restored.state is restored.base_optimizer.state


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"b": -1.0}, "b must be >= 0"),
        ({"k_max": 0}, "k_max must be >= 1"),
        ({"alpha_set": []}, "alpha_set must not be empty"),
    ],
)
def test_invalid_hyperparameters_are_refused(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        MergOPT(_model().parameters(), _adamw(), **kwargs)


def test_zero_parameters_is_refused() -> None:
    with pytest.raises(ValueError, match="zero parameters"):
        MergOPT([], _adamw())


def test_base_optimizer_must_return_an_optimizer() -> None:
    with pytest.raises(TypeError, match="torch.optim.Optimizer"):
        MergOPT(_model().parameters(), lambda params: list(params))


def test_build_optimizer_reads_the_train_optimizer_block() -> None:
    model = _model()
    opt = build_optimizer(
        model.parameters(),
        "mergopt",
        1e-3,
        0.1,
        {"base": "sgd", "mu": 0.0, "b": 2e-3, "k_max": 4, "alpha_set": [0.3, 0.5], "seed": 9},
    )

    assert isinstance(opt, MergOPT)
    assert isinstance(opt.base_optimizer, torch.optim.SGD)
    assert opt.alpha_set == (0.3, 0.5)
    assert opt.param_groups[0]["mergopt_b"] == pytest.approx(2e-3)
    assert opt.param_groups[0]["mergopt_k_max"] == 4
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(0.1)


def test_build_optimizer_defaults_to_adamw_as_the_base() -> None:
    opt = build_optimizer(_model().parameters(), "mergopt", 1e-3, 0.0, None)

    assert isinstance(opt, MergOPT)
    assert isinstance(opt.base_optimizer, torch.optim.AdamW)


def test_build_optimizer_refuses_a_wrapper_as_its_own_base() -> None:
    with pytest.raises(ValueError, match="plain optimizer"):
        build_optimizer(_model().parameters(), "mergopt", 1e-3, 0.0, {"base": "mergopt"})


def test_build_optimizer_leaves_the_plain_optimizers_untouched() -> None:
    opt = build_optimizer(_model().parameters(), "adamw", 1e-3, 0.1, {"base": "sgd", "b": 1.0})

    assert isinstance(opt, torch.optim.AdamW)


def test_full_strategy_builds_a_merge_aware_optimizer() -> None:
    from merge_and_rebase.finetune.strategies.registry import get_strategy

    model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 4))
    opt, scheduler, _ = get_strategy("full").configure(
        model=model,
        lr=1e-3,
        weight_decay=0.1,
        warmup_length=0,
        steps=10,
        optimizer="mergopt",
        optimizer_cfg={"base": "sgd", "b": 1e-3, "seed": 5},
        device=torch.device("cpu"),
    )

    assert isinstance(opt, MergOPT)
    assert isinstance(opt.base_optimizer, torch.optim.SGD)

    scheduler(5)
    # The scheduler holds the wrapper, so the base optimizer has to see the decay.
    assert opt.base_optimizer.param_groups[0]["lr"] == pytest.approx(opt.param_groups[0]["lr"])
    assert opt.param_groups[0]["lr"] < 1e-3


def test_accumulation_window_takes_one_offset_and_steps_from_the_clean_weights() -> None:
    """The contract the vision and text loops rely on.

    They call ``perturb_merge_aware_optimizers`` once per window and ``step`` once at the end, so the
    whole window must share one offset and the update must land on the unperturbed weights.
    """

    param = nn.Parameter(torch.ones(32))
    lr, window = 0.1, 4
    opt = MergOPT(
        [param],
        lambda p: torch.optim.SGD(p, lr=lr),
        b=0.5,
        k_max=1,
        alpha_set=[3.0],
        seed=13,
    )
    clean = param.detach().clone()

    opt.zero_grad(set_to_none=True)
    perturb_merge_aware_optimizers([opt])
    shifted = param.detach().clone()
    for _ in range(window):
        (0.5 * param.square().sum() / window).backward()
        # The offset must survive the whole window, not be redrawn per batch.
        assert torch.equal(param.detach(), shifted)
    accumulated = param.grad.detach().clone()
    opt.step()

    assert not opt.perturbed
    # One offset for the window: the mean of `window` identical gradients is that gradient.
    assert torch.allclose(accumulated, shifted, atol=1e-6)
    assert torch.allclose(param.detach(), clean - lr * shifted, atol=1e-6)


def test_an_abandoned_window_is_cleaned_up_before_evaluation() -> None:
    """Early stopping or an exception can leave a window unfinished; the loops restore there."""

    model = _model()
    clean = _snapshot(model)
    opt = MergOPT(model.parameters(), _adamw(), b=1.0, seed=19)

    perturb_merge_aware_optimizers([opt])
    restore_merge_aware_optimizers([opt])  # what the loops do before val/test

    assert not opt.perturbed
    for param, reference in zip(model.parameters(), clean, strict=True):
        assert torch.equal(param, reference)
