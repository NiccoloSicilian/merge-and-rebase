"""The unfused attention shim must be the same function, not a similar one.

Three things have to hold. The forward has to agree with
``nn.MultiheadAttention`` to floating-point noise; the gradients it delivers
to the two shared matrices have to agree as well, since those are the tensors
training and the fallback Gram both read; and the per-example Grams it unlocks
have to equal the ones you get by forming each example's weight gradient
explicitly, which is the whole reason for the shim.
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from merge_and_rebase.finetune.subspace_bases import accumulate_grams, input_modules
from merge_and_rebase.finetune.unfused_attention import UnfusedAttention, unfused_attention

DIM, HEADS, BATCH, TOKENS, CLASSES = 16, 4, 6, 7, 3


def _mha(batch_first: bool) -> nn.MultiheadAttention:
    torch.manual_seed(0)
    attention = nn.MultiheadAttention(DIM, HEADS, batch_first=batch_first).double().eval()
    # The zero-initialised out_proj bias hides sign errors on that path.
    with torch.no_grad():
        attention.out_proj.bias.normal_()
    return attention


@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("mask", ["none", "float", "bool"])
def test_forward_and_gradients_match_multihead_attention(batch_first: bool, mask: str) -> None:
    reference = _mha(batch_first)
    shimmed = copy.deepcopy(reference)
    shim = UnfusedAttention(shimmed)

    torch.manual_seed(1)
    shape = (BATCH, TOKENS, DIM) if batch_first else (TOKENS, BATCH, DIM)
    x = torch.randn(*shape, dtype=torch.float64)
    if mask == "none":
        attn_mask = None
    elif mask == "float":
        attn_mask = torch.triu(torch.full((TOKENS, TOKENS), -1e9, dtype=torch.float64), 1)
    else:
        attn_mask = torch.triu(torch.ones(TOKENS, TOKENS, dtype=torch.bool), 1)

    want = reference(x, x, x, need_weights=False, attn_mask=attn_mask)[0]
    got = shim(x, x, x, need_weights=False, attn_mask=attn_mask)[0]
    assert got.shape == want.shape
    assert torch.allclose(got, want, atol=1e-10), (got - want).abs().max()

    torch.manual_seed(2)
    cotangent = torch.randn_like(want)
    want.backward(cotangent)
    got.backward(cotangent)
    for name in ("in_proj_weight", "in_proj_bias"):
        a, b = getattr(reference, name).grad, getattr(shimmed, name).grad
        assert torch.allclose(a, b, atol=1e-10), (name, (a - b).abs().max())
    for name in ("weight", "bias"):
        a, b = getattr(reference.out_proj, name).grad, getattr(shimmed.out_proj, name).grad
        assert torch.allclose(a, b, atol=1e-10), (name, (a - b).abs().max())


def test_shim_shares_the_parameter_objects() -> None:
    attention = _mha(batch_first=True)
    shim = UnfusedAttention(attention)
    assert shim.qkv.weight is attention.in_proj_weight
    assert shim.qkv.bias is attention.in_proj_bias
    assert shim.out_proj.weight is attention.out_proj.weight
    assert shim.out_proj.bias is attention.out_proj.bias


class _Block(nn.Module):
    """An open_clip ResidualAttentionBlock, in miniature."""

    def __init__(self) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(DIM)
        self.attn = nn.MultiheadAttention(DIM, HEADS, batch_first=True)
        self.ln_2 = nn.LayerNorm(DIM)
        self.mlp = nn.Sequential()
        self.mlp.c_fc = nn.Linear(DIM, 4 * DIM)
        self.mlp.c_proj = nn.Linear(4 * DIM, DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln_1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp.c_proj(F.gelu(self.mlp.c_fc(self.ln_2(x))))


class _Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = _Block()
        self.head = nn.Linear(DIM, CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.block(x).mean(1))


def _net() -> tuple[_Net, list[tuple[str, nn.Parameter]]]:
    torch.manual_seed(3)
    net = _Net().double().eval()
    matrices = [
        (name, param)
        for name, param in net.named_parameters()
        if param.dim() == 2 and name.startswith("block") and "ln_" not in name
    ]
    return net, matrices


def test_unfusing_restores_the_model_even_when_the_body_raises() -> None:
    net, _ = _net()
    original = net.block.attn
    with pytest.raises(ZeroDivisionError):
        with unfused_attention(net):
            assert isinstance(net.block.attn, UnfusedAttention)
            raise ZeroDivisionError
    assert net.block.attn is original


def test_unfusing_covers_every_block_matrix() -> None:
    net, matrices = _net()
    x = torch.randn(BATCH, TOKENS, DIM, dtype=torch.float64)

    resolved, unresolved = input_modules(net, matrices, probe=lambda: net(x))
    assert sorted(unresolved) == ["block.attn.out_proj.weight"]

    with unfused_attention(net) as overrides:
        resolved, unresolved = input_modules(
            net, matrices, probe=lambda: net(x), overrides=overrides
        )
    assert unresolved == []
    assert set(resolved) == {name for name, _ in matrices}


def _relative_error(got: torch.Tensor, want: torch.Tensor) -> float:
    """Frobenius error relative to the reference.

    ``accumulate_grams`` allocates its accumulators as float32 and casts the
    activations down on the way in, so the Grams come back single-precision
    however the model is typed. The reference below is built in float64 to be
    an actual reference; the comparison therefore lives at float32 precision,
    not float64, and a tolerance of 1e-9 would only be testing the cast.
    """

    want = want.to(got.dtype)
    scale = float(want.norm())
    return float((got - want).norm()) / max(scale, 1e-30)


def _per_example_grams(
    net: _Net, matrices: list[tuple[str, nn.Parameter]], batches: list[tuple]
) -> dict[str, torch.Tensor]:
    """``sum_i G_i^T G_i`` from explicitly formed per-example gradients.

    cross_entropy averages, so the gradient autograd accumulates for a batch
    of B is ``sum_i (1/B) dL_i/dW``; each example's share carries that 1/B.
    """

    names = [name for name, _ in matrices]
    totals = {name: torch.zeros(p.shape[1], p.shape[1], dtype=torch.float64) for name, p in matrices}
    for images, labels in batches:
        size = images.shape[0]
        for i in range(size):
            net.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(images[i : i + 1]), labels[i : i + 1]) / size
            loss.backward()
            for name, param in matrices:
                assert param.grad is not None, name
                totals[name] += param.grad.T @ param.grad
    net.zero_grad(set_to_none=True)
    return {name: totals[name] / len(batches) for name in names}


def test_per_sample_gram_equals_explicit_per_example_gradients() -> None:
    net, matrices = _net()
    torch.manual_seed(4)
    batches = [
        (torch.randn(BATCH, TOKENS, DIM, dtype=torch.float64), torch.randint(0, CLASSES, (BATCH,)))
        for _ in range(3)
    ]

    logs: list[str] = []
    got, _, _ = accumulate_grams(
        model=net,
        matrices=matrices,
        loader=list(batches),
        batches=len(batches),
        kind="task",
        device=torch.device("cpu"),
        need_outputs=False,
        input_statistic="per_sample",
        output_statistic="gradient",
        log=logs.append,
    )
    assert any("4 of 4 hooked" in line for line in logs), logs

    want = _per_example_grams(net, matrices, batches)
    for name, _ in matrices:
        error = _relative_error(got[name], want[name])
        assert error < 1e-6, (name, error)


def test_default_gradient_path_is_untouched_by_the_shim() -> None:
    net, matrices = _net()
    torch.manual_seed(5)
    batches = [
        (torch.randn(BATCH, TOKENS, DIM, dtype=torch.float64), torch.randint(0, CLASSES, (BATCH,)))
        for _ in range(3)
    ]
    got, _, _ = accumulate_grams(
        model=net,
        matrices=matrices,
        loader=list(batches),
        batches=len(batches),
        kind="task",
        device=torch.device("cpu"),
        need_outputs=False,
    )
    totals = {name: torch.zeros(p.shape[1], p.shape[1], dtype=torch.float64) for name, p in matrices}
    for images, labels in batches:
        net.zero_grad(set_to_none=True)
        F.cross_entropy(net(images), labels).backward()
        for name, param in matrices:
            totals[name] += param.grad.T @ param.grad
    for name, _ in matrices:
        error = _relative_error(got[name], totals[name] / len(batches))
        assert error < 1e-6, (name, error)


# ── the real thing ─────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def visual_tower():
    """An untrained open_clip ViT-B/32 visual tower.

    ``pretrained=None`` because nothing here depends on the weights' values:
    what is under test is the wiring. Keeps the test offline.

    The skip lives here rather than at module scope on purpose: everything
    above runs on torch alone, and an environment without open_clip should
    still get to check the shim's arithmetic.
    """

    open_clip = pytest.importorskip("open_clip")
    torch.manual_seed(0)
    return open_clip.create_model("ViT-B-32", pretrained=None).visual.eval()


def test_real_tower_is_batch_first(visual_tower) -> None:
    # The per_sample einsum reads dim 0 as the example axis; this is the flag
    # that decides whether that is true.
    assert visual_tower.transformer.batch_first is True
    assert isinstance(visual_tower.transformer.resblocks[0].attn, nn.MultiheadAttention)


def test_real_tower_forward_and_gradients_survive_unfusing(visual_tower) -> None:
    torch.manual_seed(6)
    images = torch.randn(2, 3, 224, 224)
    # Captured once, before any patching. Keying on names would compare two
    # different sets: the shim shares the Parameter objects but reaches them
    # through `attn.qkv.weight` rather than `attn.in_proj_weight`, so
    # named_parameters() reports the same tensors under new names. Identity is
    # what the claim is about, so identity is what the test holds on to.
    params = list(visual_tower.named_parameters())

    def run():
        for _, param in params:
            param.grad = None
        out = visual_tower(images)
        out.square().sum().backward()
        return out.detach(), [None if p.grad is None else p.grad.clone() for _, p in params]

    want, want_grads = run()
    with unfused_attention(visual_tower):
        got, got_grads = run()
    for _, param in params:
        param.grad = None

    # fp32 through a different attention kernel: compare relative to scale.
    assert torch.allclose(got, want, rtol=1e-4, atol=1e-5), (got - want).abs().max()
    for (name, _), want_grad, got_grad in zip(params, want_grads, got_grads, strict=True):
        assert (want_grad is None) == (got_grad is None), name
        if want_grad is None:
            continue
        scale = max(float(want_grad.norm()), 1e-12)
        assert float((got_grad - want_grad).norm()) / scale < 1e-3, (
            name,
            float((got_grad - want_grad).norm()),
            scale,
        )


def test_unfusing_creates_no_new_parameters(visual_tower) -> None:
    """The shim must share, not copy: same tensors, new names."""

    before = {id(p) for _, p in visual_tower.named_parameters()}
    with unfused_attention(visual_tower):
        during = {id(p) for _, p in visual_tower.named_parameters()}
        names = {n for n, _ in visual_tower.named_parameters()}
    assert during == before
    assert not any("in_proj_weight" in n for n in names)
    assert sum("attn.qkv.weight" in n for n in names) == 12


def test_real_tower_reaches_every_block_matrix(visual_tower) -> None:
    from merge_and_rebase.finetune.subspace_bases import eligible_matrices

    matrices = eligible_matrices(list(visual_tower.named_parameters()))
    block = [(n, p) for n, p in matrices if "resblocks" in n]
    assert len(block) == 48, [n for n, _ in matrices]

    torch.manual_seed(7)
    images = torch.randn(2, 3, 224, 224)
    probe = lambda: visual_tower(images)  # noqa: E731

    _, unresolved = input_modules(visual_tower, block, probe=probe)
    assert sorted(n.rsplit(".", 2)[-2] for n in unresolved) == ["out_proj"] * 12

    with unfused_attention(visual_tower) as overrides:
        resolved, unresolved = input_modules(
            visual_tower, block, probe=probe, overrides=overrides
        )
    assert unresolved == []
    assert len(resolved) == 48
