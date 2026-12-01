"""Subspace-constrained fine-tuning for text models.

Same method as the vision path -- every eligible matrix is reparameterised as
``W = W_0 + U C V^T`` with ``U`` and ``V`` fixed before training -- with three
differences that a text model forces, each of which changes what is measured
and so is spelled out here rather than buried.

The probe is not on the logits
------------------------------
The vision reference statistics differentiate ``r^T f(x)`` on a 512-dimensional
embedding. A sequence-classification head emits three logits, and a random
direction in three dimensions samples the Jacobian far too coarsely to say
anything about which directions the model uses generically. The probe therefore
runs on the last hidden state, mean-pooled over the non-padding tokens, which
is the closest analogue of the vision embedding.

The vocabulary embedding stays out
----------------------------------
``shared.weight`` is 32128x768, shared by every task, and on T5 it is tied to
the output head. It belongs with the convolution stem and the LayerNorms in the
frozen remainder, not with the attention and feed-forward matrices: those are
what the SVD-based mergers act on, and what the method is about.

The classification head trains normally
---------------------------------------
Unlike CLIP's frozen zero-shot head, this one is randomly initialised: there is
no pre-trained ``W_0`` near which to stay, so constraining it to a subspace
around noise would be meaningless. The repository also extracts heads per task
rather than merging them, so the head never enters a task vector.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from . import subspace_bases as sb
from .strategies._subspace_parameterization import (
    bind_subspace_parameterization,
    clear_runtime_feature_cache,
)

# Shared across every expert, or not a transformer weight matrix at all.
_EXCLUDE = re.compile(
    r"(^|\.)(shared|embed_tokens|lm_head|wte|wpe|word_embeddings|position_embeddings"
    r"|token_type_embeddings|relative_attention_bias)(\.|$)"
)
# The task head: randomly initialised, trained normally, never merged.
_HEAD = re.compile(
    r"(^|\.)(classification_head|classifier|score|qa_outputs|pooler)(\.|$)"
)

ALLOWED: dict[str, Any] = {
    "k": 64,
    # Two jobs in one term. It keeps Cholesky happy, and it is a shrinkage
    # estimator with intensity delta/(1+delta) against the sqrt(p/n) sampling
    # spread of the Gram's spectrum. Kept small on purpose: a large ridge walks
    # the basis towards the `no_reference` ablation, which is a separate arm,
    # so the denominator is kept sharp and the spread is fought with samples
    # instead -- see `reference_batches`.
    "delta": 1e-2,
    # Gram terms, each over `gram_batch_size` samples: 30 x 128 = 3840, vision's
    # own budget. Rank is not what is scarce in text -- `dL/dW` sums an outer
    # product per token, so one term already spans far more directions than its
    # sample count. Accuracy is: a p x p Gram from n samples has a spectral
    # spread of order sqrt(p/n), and the criterion reads the denominator's small
    # eigenvalues, the noisiest ones. `delta` absorbs what is left.
    "batches": 30,
    # Samples per Gram term. The width is not a free knob: at 4 the Gram keeps
    # most of the per-sample variance, while vision's 128 gives a
    # mean-dominated estimate -- a different quantity, not a less noisy one.
    # Gradients are accumulated over `gram_batch_size / batch_size` loader
    # batches, so this costs the memory of the training batch, not of 128.
    "gram_batch_size": 128,
    "reference_batches": 0,
    # `probe` differentiates r^T h(x) on the mean-pooled last hidden state,
    # which exists because the vision reference set has a label space the task
    # head cannot score. A decoder-only LM needs no such surrogate: its
    # pretraining objective is self-supervised, so `lm_loss` differentiates the
    # real next-token loss on the generic corpus. That matters beyond
    # convenience. The probe's gradient is zero-mean, so A_ref's expectation is
    # independent of how many samples are aggregated into one Gram term, while
    # A_task's is not -- it is mu mu^T + Sigma/N. There is then no aggregation
    # width at which the two sides are the same kind of object. A real loss on
    # both sides makes both mu mu^T + Sigma/N, so the widths match by
    # construction instead of by tuning.
    "reference_objective": "probe",
    "reference_dataset": "wikitext",
    "reference_config": "wikitext-103-raw-v1",
    "reference_split": "train",
    "reference_size": 4096,
    # Optional, and only honoured by a corpus that carries a language column.
    # Left empty the reference spans every language the corpus has, which is
    # what "generic" means; narrowing it to the tasks' own languages is a
    # defensible alternative but a different reference set, so it is explicit.
    "reference_languages": (),
    "max_length": 128,
    "one_sided": False,
    "no_reference": False,
    # `task_objective` differentiates the task loss through the classification
    # head. Left at its random initialisation that head is noise, so A_task
    # measures how a random linear readout propagates into the backbone rather
    # than what the task needs -- CLIP has no such problem, its zero-shot head
    # is frozen and meaningful from the start. Training the head alone first
    # also gives the subspace fine-tuning a sensible starting point.
    "head_warmup_steps": 300,
    "head_warmup_lr": 1e-3,
    "cache_dir": None,
    "rebuild": False,
    # See the vision default: diagnostic only, not in the cache key.
    "save_spectrum": False,
}


def validate(settings: dict[str, Any] | None) -> dict[str, Any]:
    values = dict(settings or {})
    unknown = set(values) - set(ALLOWED)
    if unknown:
        raise ValueError(
            f"unsupported strategy.params.subspace options: {sorted(unknown)}. "
            f"Available: {sorted(ALLOWED)}"
        )
    out = dict(ALLOWED)
    out.update(values)
    out["k"] = int(out["k"])
    if out["k"] < 1:
        raise ValueError("strategy.params.subspace.k must be positive")
    out["delta"] = float(out["delta"])
    if out["delta"] < 0:
        raise ValueError("strategy.params.subspace.delta must not be negative")
    out["batches"] = int(out["batches"])
    if out["batches"] < 1:
        raise ValueError("strategy.params.subspace.batches must be positive")
    out["gram_batch_size"] = int(out["gram_batch_size"])
    if out["gram_batch_size"] < 1:
        raise ValueError("strategy.params.subspace.gram_batch_size must be positive")
    out["head_warmup_steps"] = int(out["head_warmup_steps"])
    if out["head_warmup_steps"] < 0:
        raise ValueError("strategy.params.subspace.head_warmup_steps must not be negative")
    out["head_warmup_lr"] = float(out["head_warmup_lr"])
    out["reference_batches"] = int(out["reference_batches"])
    out["reference_size"] = int(out["reference_size"])
    languages = out["reference_languages"]
    if isinstance(languages, str):
        languages = [part.strip() for part in languages.split(",") if part.strip()]
    out["reference_languages"] = tuple(languages or ())
    out["max_length"] = int(out["max_length"])
    out["one_sided"] = bool(out["one_sided"])
    out["no_reference"] = bool(out["no_reference"])
    out["rebuild"] = bool(out["rebuild"])
    out["save_spectrum"] = bool(out["save_spectrum"])
    out["reference_objective"] = str(out["reference_objective"]).strip().lower()
    if out["reference_objective"] not in {"probe", "lm_loss"}:
        raise ValueError(
            "strategy.params.subspace.reference_objective must be 'probe' or 'lm_loss'"
        )
    return out


def head_parameters(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    """The task head, which trains normally."""

    return [(name, p) for name, p in model.named_parameters() if _HEAD.search(name)]


def _embedding_parameter_ids(model: nn.Module) -> set[int]:
    """Parameters owned by an embedding module, found by type rather than name.

    The name patterns cover the architectures here, but they are a convention:
    an embedding reached under an unexpected attribute would slip through and
    end up in the subspace, where a 32128x768 table shared by every expert does
    not belong. Module type is exact.
    """

    owned: set[int] = set()
    for module in model.modules():
        if isinstance(module, (nn.Embedding, nn.EmbeddingBag)):
            owned.update(id(p) for p in module.parameters(recurse=False))
    return owned


def eligible_matrices(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    """The 2-D transformer weights: attention and feed-forward projections.

    Excludes the vocabulary and position embeddings, the relative-attention
    bias and the task head. On ``t5-v1_1-base`` this leaves 12 encoder blocks
    and 12 decoder blocks of {q, k, v, o} plus their feed-forward matrices.
    """

    embeddings = _embedding_parameter_ids(model)
    selected = [
        (name, p)
        for name, p in model.named_parameters()
        if p.dim() == 2
        and id(p) not in embeddings
        and not _EXCLUDE.search(name)
        and not _HEAD.search(name)
    ]
    if not selected:
        raise RuntimeError(
            "the text subspace selected zero matrices; the exclusion patterns "
            "may not match this architecture's parameter names"
        )
    return selected


# ── objectives ─────────────────────────────────────────────────────────────


def _forward_kwargs(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    kwargs = {"input_ids": batch["input_ids"].to(device, non_blocking=True)}
    mask = batch.get("attention_mask")
    if mask is not None:
        kwargs["attention_mask"] = mask.to(device, non_blocking=True)
    return kwargs


def task_objective(model: nn.Module, batch: dict[str, Any], device, generator=None):
    """The task's own loss, exactly as the training loop computes it."""

    del generator
    kwargs = _forward_kwargs(batch, device)
    labels = batch["labels"].to(device, non_blocking=True).long()
    outputs = model(**kwargs, labels=labels)
    loss = outputs.loss
    if loss is None:
        loss = nn.CrossEntropyLoss()(outputs.logits, labels)
    return loss


# Decoder first, deliberately. An encoder-decoder's encoder output does not
# depend on the decoder weights, so probing it would leave every decoder matrix
# with no reference signal at all -- a denominator of pure ridge, and a basis
# chosen from the task Grams alone on half the model.
_HIDDEN_ATTRS = ("decoder_hidden_states", "hidden_states", "encoder_hidden_states")
_LAST_HIDDEN_ATTRS = ("last_hidden_state", "encoder_last_hidden_state")


def _last_hidden_state(outputs: Any) -> tuple[torch.Tensor, str]:
    """The deepest representation that depends on as much of the model as
    possible, with the name of where it came from."""

    for attribute in _HIDDEN_ATTRS:
        states = getattr(outputs, attribute, None)
        if states:
            return states[-1], attribute
    for attribute in _LAST_HIDDEN_ATTRS:
        state = getattr(outputs, attribute, None)
        if state is not None:
            return state, attribute
    raise RuntimeError(
        "the model exposes no hidden states, so the reference probe has nothing "
        "to differentiate. Tried: " + ", ".join(_HIDDEN_ATTRS + _LAST_HIDDEN_ATTRS)
    )


def reference_objective(model: nn.Module, batch: dict[str, Any], device, generator=None):
    """``r^T h(x)`` on the mean-pooled last hidden state.

    Label-free, so a generic corpus needs no annotation. The input mask is
    applied only when it matches the sequence length: on an encoder-decoder the
    representation that reaches here is the decoder's, whose length is unrelated
    to the input, and masking it with the encoder's mask would be meaningless.
    """

    kwargs = _forward_kwargs(batch, device)
    outputs = model(**kwargs, output_hidden_states=True)
    last, _source = _last_hidden_state(outputs)
    mask = kwargs.get("attention_mask")
    if mask is not None and mask.shape[1] == last.shape[1]:
        weights = mask.unsqueeze(-1).to(last.dtype)
        pooled = (last * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
    else:
        pooled = last.mean(dim=1)
    pooled = pooled / (pooled.norm(dim=-1, keepdim=True) + 1e-8)
    # One direction per sample, not one per batch. ``E_r[G^T G] = J^T J`` needs
    # independent draws, and with a shared ``r`` the cross terms
    # ``sum_{i != j} G_i(r)^T G_j(r)`` do not vanish in expectation: they carry
    # a cross-sample Jacobian product, which is not the quantity wanted. Costs
    # nothing -- same forward, same backward.
    probe = torch.randn(
        pooled.shape, device=device, dtype=torch.float32, generator=generator
    )
    return (pooled.float() * probe).sum()


def causal_reference_objective(model: nn.Module, batch: dict[str, Any], device, generator=None):
    """The model's own next-token loss on the generic corpus.

    No probe and no random direction, so nothing here is a Hutchinson estimate:
    ``A_ref`` becomes the Gram of a real loss gradient, the same kind of object
    as ``A_task``. Padding is excluded from the targets, since a pad token's
    loss is not generic text modelling.
    """

    del generator
    kwargs = _forward_kwargs(batch, device)
    supplied = batch.get("labels")
    if supplied is not None:
        # An instruction corpus supervises its response only, exactly as the
        # task does. Deriving labels from input_ids here instead would make the
        # reference a plain continuation objective and reintroduce the mismatch
        # the instruction corpus exists to remove.
        labels = supplied.to(kwargs["input_ids"].device, non_blocking=True).long()
    else:
        labels = kwargs["input_ids"].clone()
        mask = kwargs.get("attention_mask")
        if mask is not None:
            labels = labels.masked_fill(mask == 0, -100)
    return model(**kwargs, labels=labels).loss


def seq2seq_lm_twin(model: nn.Module) -> nn.Module:
    """A conditional-generation view of a sequence-classification T5.

    ``T5ForSequenceClassification`` has no LM head, so there is no real loss to
    differentiate for the reference. The twin supplies one without copying any
    weight: a ``T5ForConditionalGeneration`` is built from the same config and
    then every one of its submodules -- shared, encoder, decoder, lm_head -- is
    replaced by the classifier's own, so the random initialisation is never
    used and, crucially, the Parameter *objects* are shared. That identity is
    the whole point: ``accumulate_grams`` reads ``param.grad`` off the matrices
    it was given, and a separate copy of the model would deposit gradients
    somewhere nothing looks.
    """

    from transformers import T5ForConditionalGeneration

    inner = getattr(model, "transformer", None)
    if inner is None or not hasattr(inner, "encoder") or not hasattr(inner, "decoder"):
        raise RuntimeError(
            "expected a T5ForSequenceClassification with a .transformer holding "
            f"an encoder and a decoder; got {type(model).__name__}"
        )
    twin = T5ForConditionalGeneration(model.config)
    twin.shared = inner.shared
    twin.encoder = inner.encoder
    twin.decoder = inner.decoder
    if getattr(model.config, "tie_word_embeddings", True):
        twin.lm_head.weight = inner.shared.weight
    twin.to(next(inner.parameters()).device)

    shared_ids = {id(p) for p in inner.parameters()}
    owned = [n for n, p in twin.named_parameters() if id(p) not in shared_ids]
    if owned:
        raise RuntimeError(
            f"the twin still owns parameters the classifier does not: {owned[:5]}. "
            "Their gradients would be discarded."
        )
    return twin


def seq2seq_reference_objective(twin: nn.Module):
    """``objective(model, batch, device, generator)`` over the LM twin.

    A prefix split rather than T5's span corruption: the encoder reads the
    first half of the passage and the decoder predicts the second. It is a
    real loss with a non-zero-mean gradient, which is the property that
    matters here, and it drives the decoder -- probing only the encoder would
    leave every decoder matrix with no denominator at all.

    One honest limit. On a decoder-only backbone the reference and the task are
    the same objective, so the two Grams are the same kind of object outright.
    Here the task is a three-way classification through a trained head while
    the reference is generation, so this removes the zero-mean/width asymmetry
    of the probe without making the two modes identical.
    """

    def objective(model, batch, device, generator=None):
        del model, generator
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch.get("attention_mask")
        if mask is not None:
            mask = mask.to(device, non_blocking=True)
        width = input_ids.shape[1]
        cut = max(1, width // 2)
        source, target = input_ids[:, :cut], input_ids[:, cut:]
        if target.shape[1] == 0:
            raise RuntimeError(
                "the reference sequences are too short to split into a prefix "
                "and a continuation; raise max_length"
            )
        labels = target.clone()
        if mask is not None:
            labels = labels.masked_fill(mask[:, cut:] == 0, -100)
            mask = mask[:, :cut]
        if bool((labels != -100).sum() == 0):
            raise RuntimeError("a reference batch had no supervised target token")
        return twin(input_ids=source, attention_mask=mask, labels=labels).loss

    return objective


def _label_count(model: nn.Module) -> int:
    """Classes the head emits, for the chance-level reference in the log."""

    for name, parameter in head_parameters(model):
        if parameter.dim() == 2 and "out_proj" in name:
            return int(parameter.shape[0])
    config = getattr(model, "config", None)
    return int(getattr(config, "num_labels", 0) or 0)


def warm_up_head(
    *,
    model: nn.Module,
    loader: Iterable[Any],
    steps: int,
    lr: float,
    device: torch.device,
    log: Callable[[str], None],
) -> None:
    """Train the classification head alone, backbone frozen, before the Grams.

    Two things depend on it. ``A_task`` is the gradient of the task loss, which
    reaches the backbone *through* this head: at random initialisation it
    reports how an arbitrary linear readout propagates, which is not the task.
    And the subspace fine-tuning that follows starts from a head that already
    separates the classes instead of from noise.

    Deliberately no scheduler and no validation: this is not training, it is
    removing noise from a measurement, and the head is retrained anyway by the
    caller's own loop.
    """

    head = head_parameters(model)
    if steps <= 0 or not head:
        return
    for _, parameter in model.named_parameters():
        parameter.requires_grad_(False)
    for _, parameter in head:
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW([p for _, p in head], lr=lr)
    was_training = model.training
    model.train()
    iterator = iter(loader)
    # Windowed means, not single-batch losses. A batch of 4 on a binary task
    # swings either side of chance (ln 2 = 0.693) purely on which examples it
    # drew, so one reading says nothing and first-against-last says less.
    every = max(1, steps // 5)
    window: list[float] = []
    windows: list[float] = []
    for step in range(steps):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        loss = task_objective(model, batch, device)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        window.append(float(loss.detach()))
        if (step + 1) % every == 0:
            mean = sum(window) / len(window)
            windows.append(mean)
            log(f"head warm-up: {step + 1}/{steps} loss={mean:.4f} (media su {len(window)})")
            window = []
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    if windows:
        classes = _label_count(model)
        chance = math.log(classes) if classes > 1 else float("nan")
        verdict = "ok" if windows[-1] < windows[0] else "NESSUN MIGLIORAMENTO"
        log(
            f"head warm-up: loss {windows[0]:.4f} -> {windows[-1]:.4f} over "
            f"{steps} steps [{verdict}]; a caso su {classes} classi = {chance:.4f}"
        )


# ── the reference corpus ───────────────────────────────────────────────────


# Prompt/response column pairs, most specific first. `inputs`/`targets` is the
# Aya layout; the rest cover the common instruction-tuning schemas.
_INSTRUCTION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("inputs", "targets"),
    ("prompt", "answer"),
    ("prompt", "completion"),
    ("instruction", "response"),
    ("question", "answer"),
    ("input", "output"),
)

_LANGUAGE_COLUMNS: tuple[str, ...] = ("language", "language_code", "lang")


def _instruction_reference_loader(
    *,
    data: Any,
    name: str,
    split: str,
    pair: tuple[str, str],
    settings: dict[str, Any],
    tokenizer: Any,
    batch_size: int,
    seed: int,
    log: Callable[[str], None],
):
    """A reference corpus of generic instructions, supervised on the response.

    This is the branch that matters for an instruction-tuned backbone. A
    continuation corpus such as wikitext never exercises the prompt/response
    mode, so everything the experts share -- instruction following, answer
    formatting, chat structure -- is absent from ``A_ref``, is therefore never
    suppressed, and is therefore selected. Every expert would then choose the
    same shared subspace, which is the interference the method exists to avoid.

    Rows are encoded through the task's own ``encode_prompt_response``, so the
    supervision placement and the truncation rule are identical on both sides
    by construction rather than by agreement.
    """

    from ..data.trace_loaders import encode_prompt_response

    prompt_key, response_key = pair
    languages = tuple(settings.get("reference_languages") or ())
    if languages:
        column = next((c for c in _LANGUAGE_COLUMNS if c in data.column_names), None)
        if column is None:
            raise RuntimeError(
                f"reference_languages was set but {name} has no language column; "
                f"found {sorted(data.column_names)}"
            )
        wanted = {str(value).strip().lower() for value in languages}
        before = len(data)
        data = data.filter(lambda row: str(row[column]).strip().lower() in wanted)
        log(f"reference corpus {name}: {len(data)}/{before} rows in {sorted(wanted)}")
        if len(data) == 0:
            raise RuntimeError(
                f"reference_languages {sorted(wanted)} matched no rows of {name}"
            )

    limit = int(settings["reference_size"])
    if limit and limit < len(data):
        data = data.shuffle(seed=seed).select(range(limit))

    max_length = int(settings["max_length"])
    features: list[dict[str, list[int]]] = []
    for prompt, response in zip(data[prompt_key], data[response_key], strict=False):
        if not isinstance(prompt, str) or not isinstance(response, str):
            continue
        if not prompt.strip() or not response.strip():
            continue
        encoded = encode_prompt_response(
            prompt=prompt, answer=response, tokenizer=tokenizer,
            max_length=max_length, prompt_truncation="left",
        )
        if encoded is not None:
            features.append(encoded)
    if not features:
        raise RuntimeError(f"{name} yielded no usable instruction rows")
    log(
        f"reference corpus {name} ({prompt_key}/{response_key}): {len(features)} "
        f"rows from split {split!r}, response-supervised"
    )

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise RuntimeError("the tokenizer has neither a pad nor an eos token")

    class _Corpus(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return len(features)

        def __getitem__(self, index: int) -> dict[str, list[int]]:
            return features[index]

    def collate(rows: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        width = max(len(row["input_ids"]) for row in rows)
        input_ids = torch.full((len(rows), width), int(pad_id), dtype=torch.long)
        labels = torch.full((len(rows), width), -100, dtype=torch.long)
        attention = torch.zeros((len(rows), width), dtype=torch.long)
        for index, row in enumerate(rows):
            length = len(row["input_ids"])
            input_ids[index, :length] = torch.tensor(row["input_ids"], dtype=torch.long)
            labels[index, :length] = torch.tensor(row["labels"], dtype=torch.long)
            attention[index, :length] = 1
        return {"input_ids": input_ids, "attention_mask": attention, "labels": labels}

    return torch.utils.data.DataLoader(
        _Corpus(), batch_size=batch_size, shuffle=True, num_workers=0,
        collate_fn=collate, drop_last=True,
        generator=torch.Generator().manual_seed(seed + 1),
    )


def reference_loader(
    settings: dict[str, Any],
    tokenizer: Any,
    batch_size: int,
    seed: int,
    log: Callable[[str], None],
):
    """A loader of generic text, tokenised with the model's own tokenizer.

    Deliberately independent of the NLI loaders: the reference set must not be
    one of the tasks being merged, and the probe needs no labels, so going
    through a task loader would only impose a label space that is never read.
    """

    from datasets import load_dataset

    name = str(settings["reference_dataset"])
    config = settings["reference_config"] or None
    split = str(settings["reference_split"])
    limit = int(settings["reference_size"])
    # Recent `datasets` rejects a bare repository id, so a configured short
    # name is resolved the same way the NLI loaders resolve theirs.
    from ..data.text_loaders import canonical_dataset_paths

    data = None
    errors: list[str] = []
    for candidate in canonical_dataset_paths(name):
        try:
            data = load_dataset(candidate, config, split=split)
            name = candidate
            break
        except Exception as exc:
            errors.append(f"{candidate}: {type(exc).__name__}: {exc}")
    if data is None:
        raise RuntimeError(
            "could not load the reference corpus. Tried:\n  " + "\n  ".join(errors)
        )

    pair = next(
        (
            (prompt_key, response_key)
            for prompt_key, response_key in _INSTRUCTION_COLUMNS
            if prompt_key in data.column_names and response_key in data.column_names
        ),
        None,
    )
    if pair is not None:
        return _instruction_reference_loader(
            data=data, name=name, split=split, pair=pair, settings=settings,
            tokenizer=tokenizer, batch_size=batch_size, seed=seed, log=log,
        )

    column = next(
        (c for c in ("text", "sentence", "content", "document") if c in data.column_names),
        None,
    )
    if column is None:
        raise RuntimeError(
            f"{name} exposes no text column; found {data.column_names}"
        )
    if limit and limit < len(data):
        data = data.shuffle(seed=seed).select(range(limit))
    # Blank lines are a third of wikitext and carry no signal; a probe batch of
    # padding would contribute a gradient of almost nothing and dilute the
    # estimate.
    rows = [t for t in data[column] if isinstance(t, str) and len(t.strip()) > 32]
    if not rows:
        raise RuntimeError(f"{name} yielded no usable text rows")
    log(f"reference corpus {name}: {len(rows)} rows from split {split!r}")

    max_length = int(settings["max_length"])

    class _Corpus(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return len(rows)

        def __getitem__(self, index: int) -> str:
            return rows[index]

    def collate(texts: list[str]) -> dict[str, torch.Tensor]:
        encoded = tokenizer(
            list(texts), padding=True, truncation=True,
            max_length=max_length, return_tensors="pt",
        )
        return {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}

    return torch.utils.data.DataLoader(
        _Corpus(), batch_size=batch_size, shuffle=True, num_workers=0,
        collate_fn=collate, drop_last=True,
        generator=torch.Generator().manual_seed(seed + 1),
    )


# ── entry point ────────────────────────────────────────────────────────────


def prepare(
    *,
    model: nn.Module,
    settings: dict[str, Any] | None,
    task: str,
    train_loader: Iterable[Any],
    tokenizer: Any,
    batch_size: int,
    device: torch.device,
    seed: int,
    model_tag: str,
    cache_root: Path,
    log: Callable[[str], None],
) -> dict[str, Any]:
    """Build or load the bases, bind the parameterisation, set requires_grad.

    Leaves the model with exactly the cores and the task head trainable, so the
    caller's generic ``[p for p in model.parameters() if p.requires_grad]``
    collects the right set without knowing about any of this.
    """

    values = validate(settings)
    matrices = eligible_matrices(model)
    head = head_parameters(model)
    shapes: dict[tuple[int, int], int] = {}
    for _, p in matrices:
        shapes[tuple(p.shape)] = shapes.get(tuple(p.shape), 0) + 1
    log(
        f"{len(matrices)} eligible matrices, k={values['k']}"
        + (" (one-sided)" if values["one_sided"] else " (both sides)")
        + f"; head tensors trained normally: {len(head)}"
    )
    log("  " + ", ".join(f"{c}x({s[0]}x{s[1]})" for s, c in sorted(shapes.items())))

    warm_up_head(
        model=model, loader=train_loader, steps=values["head_warmup_steps"],
        lr=values["head_warmup_lr"], device=device, log=log,
    )

    cache_key = str(sb.cache_key(
        model_name=model_tag,
        pretrained="hf",
        task=task,
        k=values["k"],
        delta=values["delta"],
        one_sided=values["one_sided"],
        no_reference=values["no_reference"],
        batches=values["batches"],
        reference_datasets=(
            () if values["no_reference"]
            else (
                f"{values['reference_dataset']}/{values['reference_config']}"
                # Appended only for a non-default objective, so the keys of the
                # probe runs already cached on disk are unchanged.
                + ("" if values["reference_objective"] == "probe"
                   else f":{values['reference_objective']}"),
            )
        ),
        seed=seed,
        gram_batch_size=values["gram_batch_size"],
        head_warmup_steps=values["head_warmup_steps"],
    ))
    if not values["no_reference"]:
        suffix = f"_mb{batch_size}"
        cache_key = (
            f"{cache_key[:-3]}{suffix}.pt"
            if cache_key.endswith(".pt")
            else f"{cache_key}{suffix}"
        )
    path = Path(values["cache_dir"] or (cache_root / "subspace_bases")) / cache_key

    bases = None if values["rebuild"] else sb.load_cached(path, matrices)
    if bases is not None:
        log(f"bases loaded from {path}")
    else:
        for _, p in model.named_parameters():
            p.requires_grad_(False)
        for _, p in matrices:
            p.requires_grad_(True)

        micro = max(1, values["gram_batch_size"] // batch_size)
        effective = micro * batch_size
        samples = values["batches"] * effective
        width = max(max(p.shape) for _, p in matrices)
        # Both sides, separately. The criterion reads A_task's top -- which its
        # mean determines well -- but A_ref's bottom, so an under-sampled
        # denominator is the one that actually bends the selection. Reporting
        # only the task budget hid that the reference ran on the same 30 terms.
        reference_samples = (
            0 if values["no_reference"]
            else (values["reference_batches"] or values["batches"]) * effective
        )
        for label, n in (("task", samples), ("reference", reference_samples)):
            if n and n < 4 * width:
                log(
                    f"WARNING: {label} Grams estimated from {n} samples for widths "
                    f"up to {width}x{width}, so p/n = {width / n:.2f} and the "
                    f"spectrum's sampling spread is around {100 * (width / n) ** 0.5:.0f}%. "
                    f"delta={values['delta']:g} shrinks by "
                    f"{100 * values['delta'] / (1 + values['delta']):.0f}%."
                    + (
                        " The task split caps this; it cannot be raised much."
                        if label == "task"
                        else " Raise reference_batches (and reference_size with it)."
                    )
                )
        log(
            f"task gradients: {values['batches']} Gram terms of {effective} "
            f"samples ({micro} x {batch_size} accumulated) = {samples} samples"
        )
        need_outputs = not values["one_sided"]
        task_inputs, task_outputs, seen = sb.accumulate_grams(
            model=model, matrices=matrices, loader=train_loader,
            batches=values["batches"], kind="task", device=device, log=log,
            objective=task_objective, micro_batches=micro,
            need_outputs=need_outputs,
        )
        # Off the GPU before the reference pass runs. `top_directions` casts to
        # fp64 on CPU regardless, so these never needed device memory past the
        # accumulation -- and holding both sets at once is what leaves too
        # little for the reference pass's own activations.
        task_inputs = {n: v.cpu() for n, v in task_inputs.items()}
        task_outputs = {n: v.cpu() for n, v in task_outputs.items()}
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        dead = [n for n, _ in matrices if float(torch.diagonal(task_inputs[n]).sum()) <= 0]
        if dead:
            raise RuntimeError(
                f"{len(dead)} matrix/matrices received no gradient from the task "
                f"loss: {dead[:8]}. On an encoder-decoder, the decoder is not on "
                f"the forward path of every head; exclude it or use a task that "
                f"drives it."
            )

        reference_batches = values["reference_batches"] or values["batches"]
        if values["no_reference"]:
            log("no_reference: the denominator is the identity")
            reference_inputs = {n: torch.eye(p.shape[1], device=device) for n, p in matrices}
            reference_outputs = (
                {n: torch.eye(p.shape[0], device=device) for n, p in matrices}
                if need_outputs else {}
            )
            reference_batches = 0
        else:
            use_lm_loss = values["reference_objective"] == "lm_loss"
            if use_lm_loss and bool(getattr(model.config, "is_encoder_decoder", False)):
                # No LM head on a sequence-classification T5; borrow one that
                # shares the very same parameters.
                twin = seq2seq_lm_twin(model)
                log("lm_loss: prefix-LM through a weight-sharing T5ForConditionalGeneration")
                objective = seq2seq_reference_objective(twin)
                reference_micro = micro
            elif use_lm_loss:
                # A real loss on both sides, so both Grams are mu mu^T +
                # Sigma/N: the width is matched to the task's rather than
                # dropped to one, because here it is a property of the
                # estimand and not only of the estimator's variance.
                objective = causal_reference_objective
                reference_micro = micro
            else:
                # The probe is zero-mean, so width changes only the variance.
                # One loader batch per Gram term keeps the fewest cross terms
                # sum_{i != j} g_i^T g_j, which are noise here.
                objective = reference_objective
                reference_micro = 1
                reference_batches *= micro
            loader = reference_loader(values, tokenizer, batch_size, seed, log)
            log(
                f"reference gradients ({values['reference_objective']}): "
                f"{reference_batches} Gram terms of "
                f"{reference_micro * batch_size} samples "
                f"({reference_micro} x {batch_size} accumulated) = "
                f"{reference_batches * reference_micro * batch_size} samples"
            )
            generator = torch.Generator(device=device).manual_seed(seed + 2)
            reference_inputs, reference_outputs, reference_batches = sb.accumulate_grams(
                model=model, matrices=matrices, loader=loader,
                batches=reference_batches, kind="reference", device=device,
                generator=generator, log=log, objective=objective,
                micro_batches=reference_micro, need_outputs=need_outputs,
            )

        if not values["no_reference"]:
            # A matrix with a zero reference Gram would be chosen from the task
            # statistics alone, with the ridge as its only denominator: not the
            # method, and invisible in the result.
            blind = [
                n for n, _ in matrices
                if float(torch.diagonal(reference_inputs[n]).sum()) <= 0
            ]
            if blind:
                raise RuntimeError(
                    f"{len(blind)} matrix/matrices received no gradient from the "
                    f"reference probe, so they have no denominator: {blind[:8]}. "
                    f"The probe must depend on every matrix in the subspace."
                )

        reference_inputs = {n: v.cpu() for n, v in reference_inputs.items()}
        reference_outputs = {n: v.cpu() for n, v in reference_outputs.items()}
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        log("solving the eigenproblems (fp64, on CPU)")
        bases, report, spectra = sb.solve_bases(
            matrices=matrices,
            task_inputs=task_inputs, task_outputs=task_outputs,
            reference_inputs=reference_inputs, reference_outputs=reference_outputs,
            k=values["k"], delta=values["delta"], one_sided=values["one_sided"],
            seed=seed, no_reference=values["no_reference"], log=log,
            save_spectrum=values["save_spectrum"],
        )
        sb.save_cached(
            path, bases=bases, report=report, spectra=spectra,
            meta={
                "task": task, "model": model_tag, "k": values["k"],
                "delta": values["delta"], "one_sided": values["one_sided"],
                "no_reference": values["no_reference"],
                "task_batches": seen, "reference_batches": reference_batches,
                "gram_batch_size": effective,
                "reference_gram_batch_size": batch_size,
                "gram_samples": samples,
                "head_warmup_steps": values["head_warmup_steps"],
                "reference_dataset": None if values["no_reference"] else values["reference_dataset"],
                "reference_config": None if values["no_reference"] else values["reference_config"],
                "probe": "mean-pooled last hidden state",
                "reference_objective": values["reference_objective"],
                "reference_languages": list(values["reference_languages"]),
                "batch_size": batch_size, "seed": seed,
                "matrices": [n for n, _ in matrices],
            },
        )
        log(f"bases saved to {path}")
        del task_inputs, task_outputs, reference_inputs, reference_outputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # On CPU: this is only read once, for the drift check below, and on a 1B
    # backbone a GPU-side copy of all 112 matrices is 4.4 GB competing with the
    # parameterisation that is about to be built.
    before = {n: p.detach().to("cpu").clone() for n, p in matrices}
    for _, p in model.named_parameters():
        p.requires_grad_(False)
    named = list(model.named_parameters())
    clear_runtime_feature_cache(model)
    cores = bind_subspace_parameterization(
        model=model, named_params=named,
        bases={n: bases[n] for n, _ in matrices}, device=device,
    )
    # The head is new weights, not a displacement from anything, so it trains
    # normally. It is extracted per task and never merged.
    for _, p in head_parameters(model):
        p.requires_grad_(True)

    current = model._current_param_map()
    drift = max(
        float((current[n].detach().to("cpu") - w).abs().max()) for n, w in before.items()
    )
    log(
        f"{sum(c.numel() for c in cores)} core parameters, "
        f"{sum(p.numel() for _, p in head_parameters(model))} head parameters; "
        f"max |W - W_0| at init = {drift:.3e} {'[ok]' if drift < 1e-5 else '[FAIL]'}"
    )
    if drift >= 1e-5:
        raise RuntimeError(
            "the subspace parameterisation does not start at the pre-trained "
            "weights; refusing to train"
        )
    return {
        "subspace_matrices": len(matrices),
        "subspace_k": values["k"],
        "subspace_delta": values["delta"],
        "subspace_one_sided": values["one_sided"],
        "subspace_no_reference": values["no_reference"],
        "subspace_reference_objective": values["reference_objective"],
        "subspace_gram_batch_size": values["gram_batch_size"],
        "subspace_head_warmup_steps": values["head_warmup_steps"],
        "subspace_cores": int(sum(c.numel() for c in cores)),
        "subspace_head_params": int(sum(p.numel() for _, p in head_parameters(model))),
    }
