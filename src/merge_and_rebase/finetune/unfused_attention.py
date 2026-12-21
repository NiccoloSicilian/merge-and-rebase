"""``nn.MultiheadAttention`` with its two matrices at module boundaries.

Per-example second moments need both halves of the rank-one weight gradient
``G_i = delta_i x_i^T``: the input the weight multiplies, and the gradient at
the weight's own output. PyTorch hands those out only at module boundaries --
a forward pre-hook sees a module's input, a full backward hook sees the
gradient at its output -- so the pair is reachable exactly when the weight's
input is the module's input *and* its output is the module's output. That is
the shape of ``nn.Linear``, and it is not the shape of
``nn.MultiheadAttention``, which holds two matrices with the whole attention
between them::

      x(C) --[in_proj_weight 3C x C]--> qkv(3C) --attn--> ctx(C) --[out_proj]--> y(C)
        ^                                                                        ^
        the only pre-hook                                   the only backward hook

``in_proj_weight`` receives the module's input but emits ``qkv``, which never
crosses the boundary; the backward hook offers a C-wide delta where a 3C-wide
one is needed. ``out_proj`` is worse: ``F.multi_head_attention_forward``
applies it functionally, as ``linear(attn_output, out_proj.weight, ...)``, so
the ``out_proj`` submodule is never called and its own hooks never fire at
all. On an open_clip ViT-B/32 that is 24 of the 48 block matrices, a third of
the matrix parameters, invisible to any per-example statistic.

``unfused_attention`` swaps each attention module for one that routes the same
arithmetic through two ``nn.Linear`` boundaries. The shim **shares the
original Parameter objects** rather than copying them: ``qkv.weight`` *is*
``mha.in_proj_weight``. Gradients therefore accumulate into the same
``.grad`` tensors as before, the fused parameterisation is untouched -- the
qkv projection stays one 3C x C matrix, not three -- and there is nothing that
can drift out of sync, because there is no second copy.

Self-attention only, which is what a vision tower uses.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn

__all__ = ["UnfusedAttention", "unfused_attention"]


class UnfusedAttention(nn.Module):
    """Drop-in forward replacement for a self-attention ``nn.MultiheadAttention``.

    Holds no weights of its own: ``qkv`` and ``out_proj`` wrap the parameters
    of the module passed in.
    """

    def __init__(self, mha: nn.MultiheadAttention) -> None:
        super().__init__()
        if not getattr(mha, "_qkv_same_embed_dim", True):
            raise RuntimeError(
                "attention with separate q/k/v embedding dims is not supported; "
                "this shim assumes the fused in_proj_weight"
            )
        self.embed_dim = int(mha.embed_dim)
        self.num_heads = int(mha.num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.batch_first = bool(getattr(mha, "batch_first", False))
        # Dropout is only ever read to refuse it: these statistics run under
        # model.eval(), where attention dropout is the identity, and a shim
        # that silently dropped it in train mode would be a different model.
        self.dropout = float(getattr(mha, "dropout", 0.0))

        self.qkv = nn.Linear(
            self.embed_dim, 3 * self.embed_dim, bias=mha.in_proj_bias is not None
        )
        self.out_proj = nn.Linear(
            self.embed_dim, self.embed_dim, bias=mha.out_proj.bias is not None
        )
        # The same Parameter objects, not copies. This is the whole point: the
        # autograd graph still ends at the tensors the caller holds in its
        # `matrices` list, so .grad keeps accumulating where it did before.
        self.qkv.weight = mha.in_proj_weight
        self.out_proj.weight = mha.out_proj.weight
        if mha.in_proj_bias is not None:
            self.qkv.bias = mha.in_proj_bias
        if mha.out_proj.bias is not None:
            self.out_proj.bias = mha.out_proj.bias

    def _mask(self, attn_mask: torch.Tensor | None, batch: int, dtype: torch.dtype):
        """``nn.MultiheadAttention``'s mask convention translated to SDPA's.

        The two disagree on booleans: MHA masks *out* where the mask is True,
        SDPA attends where it is True. Getting this backwards would attend to
        exactly the positions meant to be hidden.
        """
        if attn_mask is None:
            return None
        if attn_mask.dtype == torch.bool:
            mask = ~attn_mask
        else:
            mask = attn_mask.to(dtype)
        if mask.dim() == 2:
            return mask
        if mask.dim() == 3:
            heads = self.num_heads
            if mask.shape[0] != batch * heads:
                raise RuntimeError(
                    f"3-D attn_mask has leading dim {mask.shape[0]}, expected "
                    f"batch*heads = {batch * heads}"
                )
            return mask.view(batch, heads, mask.shape[1], mask.shape[2])
        raise RuntimeError(f"attn_mask must be 2-D or 3-D, got {mask.dim()}-D")

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        value: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        need_weights: bool = True,
        attn_mask: torch.Tensor | None = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ) -> tuple[torch.Tensor, None]:
        if key is not None and key is not query:
            raise RuntimeError("UnfusedAttention is self-attention only; key is not query")
        if value is not None and value is not query:
            raise RuntimeError("UnfusedAttention is self-attention only; value is not query")
        if key_padding_mask is not None:
            raise RuntimeError("UnfusedAttention does not implement key_padding_mask")
        if need_weights:
            # open_clip always passes need_weights=False and takes [0]. Anyone
            # who wants the weights wants the real module.
            raise RuntimeError("UnfusedAttention does not return attention weights")
        if self.dropout and self.training:
            raise RuntimeError(
                f"UnfusedAttention refuses to run in train mode with dropout={self.dropout}; "
                "the statistics pass is expected to be under model.eval()"
            )

        x = query if self.batch_first else query.transpose(0, 1)
        batch, length, _ = x.shape
        q, k, v = self.qkv(x).split(self.embed_dim, dim=-1)

        def heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

        y = F.scaled_dot_product_attention(
            heads(q),
            heads(k),
            heads(v),
            attn_mask=self._mask(attn_mask, batch, x.dtype),
            dropout_p=0.0,
            is_causal=is_causal,
        )
        y = y.transpose(1, 2).reshape(batch, length, self.embed_dim)
        y = self.out_proj(y)
        if not self.batch_first:
            y = y.transpose(0, 1)
        return y, None


@contextmanager
def unfused_attention(
    model: nn.Module, *, log=None
) -> Iterator[Mapping[str, nn.Module]]:
    """Put every self-attention's two matrices behind ``nn.Linear`` boundaries.

    Yields the mapping from parameter name to the module that now receives
    exactly the input that parameter multiplies, for
    :func:`~merge_and_rebase.finetune.subspace_bases.input_modules` to use in
    place of the attribute owner. The originals are restored on the way out,
    including when the body raises -- the model handed in is the one being
    trained, and leaving it patched would be worse than not patching at all.
    """

    swapped: list[tuple[nn.Module, str, nn.MultiheadAttention]] = []
    overrides: dict[str, nn.Module] = {}
    modules = dict(model.named_modules())
    try:
        for path, module in list(modules.items()):
            if not isinstance(module, nn.MultiheadAttention):
                continue
            if not getattr(module, "_qkv_same_embed_dim", True):
                # Cross-attention with its own kdim/vdim keeps separate
                # q/k/v projections, which are already Linear boundaries.
                continue
            parent_path, _, leaf = path.rpartition(".")
            parent = modules.get(parent_path) if parent_path else model
            if parent is None or getattr(parent, leaf, None) is not module:
                continue
            shim = UnfusedAttention(module)
            setattr(parent, leaf, shim)
            swapped.append((parent, leaf, module))
            overrides[f"{path}.in_proj_weight"] = shim.qkv
            overrides[f"{path}.out_proj.weight"] = shim.out_proj
        if log is not None and swapped:
            log(
                f"attention unfused for the statistics pass: {len(swapped)} modules, "
                f"{2 * len(swapped)} matrices that had no boundary now have one "
                f"(in_proj's 3C-wide delta and out_proj's input)"
            )
        yield overrides
    finally:
        for parent, leaf, original in reversed(swapped):
            setattr(parent, leaf, original)
