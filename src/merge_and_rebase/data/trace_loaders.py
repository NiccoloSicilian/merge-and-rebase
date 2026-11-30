"""The seven TRACE tasks as causal-LM instruction data.

TRACE (Wang et al., 2023) is a continual-learning suite of eight heterogeneous
tasks; the merging literature uses seven of them, dropping Py150. Every task is
generative -- a ``prompt`` string and an ``answer`` string -- so unlike the NLI
loaders in ``text_loaders.py`` there is no label space, no head, and no
classification accuracy. Supervision is on the answer tokens only.

The data comes from ``yanggangu/SMAT-TRACE``, the frozen splits released with
SMAT (Gu et al., 2026, arXiv:2609.33437). Using their split files rather than
re-deriving splits from the upstream TRACE release is deliberate: the numbers
this repository wants to sit beside -- Llama-3.2-1B-Instruct, Task Arithmetic,
FT 42.64 against SMAT 46.11 -- were measured on exactly these rows, and a
re-split would silently make the comparison incomparable. The splits are named
``train`` / ``dev`` / ``eval``; ``dev`` selects the merging coefficient and
``eval`` is reported.

Truncation
----------
The paper truncates at 512 tokens and says it appends EOS before truncation and
supervises it when retained. Taken literally -- build ``prompt + answer + EOS``
and cut the right -- a MeetingBank example whose prompt alone runs past 512
tokens keeps no answer token at all, every label is ``-100``, and the loss for
that row is NaN rather than zero. MeetingBank prompts reach 10.4k characters, so
this is the common case there, not an edge case.

``prompt_truncation="left"`` (the default) therefore trims the *prompt* from the
left to make room for the whole answer, keeping the tail of the prompt where the
instruction and the question live. Every row then contributes supervision. The
EOS clause still applies: when the answer alone fills the budget, the answer is
cut from the right and the EOS goes with it. ``prompt_truncation="right"`` is
the literal reading, and drops rows left with no supervised token; the count is
reported in the metadata either way.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from .text_loaders import NLITokenizedData


# Canonical spelling, in the order the SMAT paper lists them.
TRACE_TASKS: tuple[str, ...] = (
    "C-STANCE",
    "FOMC",
    "MeetingBank",
    "ScienceQA",
    "NumGLUE-cm",
    "NumGLUE-ds",
    "20Minuten",
)

TRACE_HF_PATH = "yanggangu/SMAT-TRACE"

# Per-task epoch counts from the SMAT appendix, which follows MergOPT. Kept here
# rather than only in the YAML so a config that omits them is still reproducible.
TRACE_EPOCHS: dict[str, int] = {
    "C-STANCE": 5,
    "FOMC": 3,
    "MeetingBank": 7,
    "ScienceQA": 3,
    "NumGLUE-cm": 5,
    "NumGLUE-ds": 5,
    "20Minuten": 7,
}

# The metric each task is scored with, on a 0-100 scale.
TRACE_METRICS: dict[str, str] = {
    "C-STANCE": "accuracy",
    "FOMC": "accuracy",
    "MeetingBank": "rouge_l",
    "ScienceQA": "accuracy",
    "NumGLUE-cm": "accuracy",
    "NumGLUE-ds": "accuracy",
    "20Minuten": "sari",
}

_SPLIT_ALIASES: dict[str, str] = {
    "train": "train",
    "dev": "dev",
    "validation": "dev",
    "val": "dev",
    "eval": "eval",
    "test": "eval",
}


def canonical_task(task: str) -> str:
    """Resolve a task name case- and punctuation-insensitively.

    ``cstance``, ``c-stance``, ``C_STANCE`` and ``C-STANCE`` are the same task;
    config files and command lines spell it every way.
    """

    key = str(task).strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    for name in TRACE_TASKS:
        if name.lower().replace("-", "") == key:
            return name
    raise ValueError(f"Unknown TRACE task '{task}'. Supported: {list(TRACE_TASKS)}")


def canonical_split(split: str) -> str:
    key = str(split).strip().lower()
    if key not in _SPLIT_ALIASES:
        raise ValueError(
            f"Unknown split '{split}'. Supported: {sorted(set(_SPLIT_ALIASES))}"
        )
    return _SPLIT_ALIASES[key]


@dataclass(frozen=True)
class TraceTaskData:
    task: str
    prompts: list[str]
    answers: list[str]
    meta: dict[str, Any]

    def __len__(self) -> int:
        return len(self.prompts)


def build_trace_task_data(
    *,
    task: str,
    split: str = "train",
    max_samples: int | None = None,
) -> TraceTaskData:
    """Load one TRACE task split as parallel prompt/answer lists."""

    from datasets import load_dataset

    name = canonical_task(task)
    hf_split = canonical_split(split)
    data = load_dataset(TRACE_HF_PATH, name=name, split=hf_split)

    columns = set(data.column_names)
    missing = {"prompt", "answer"} - columns
    if missing:
        raise RuntimeError(
            f"{TRACE_HF_PATH}/{name}:{hf_split} is missing {sorted(missing)}; "
            f"found {sorted(columns)}"
        )

    prompts = [str(p) for p in data["prompt"]]
    answers = [str(a) for a in data["answer"]]
    if max_samples is not None:
        limit = max(0, int(max_samples))
        prompts, answers = prompts[:limit], answers[:limit]
    if not prompts:
        raise ValueError(f"No examples loaded for TRACE task '{name}' (split '{hf_split}').")

    meta = {
        "task": name,
        "hf_path": TRACE_HF_PATH,
        "hf_config": name,
        "hf_split": hf_split,
        "num_examples": len(prompts),
        "metric": TRACE_METRICS[name],
    }
    return TraceTaskData(task=name, prompts=prompts, answers=answers, meta=meta)


class _TraceDataset(Dataset):
    def __init__(self, features: list[dict[str, list[int]]]) -> None:
        self.features = features

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.features[index]


def encode_prompt_response(
    *,
    prompt: str,
    answer: str,
    tokenizer: Any,
    max_length: int,
    prompt_truncation: str,
) -> dict[str, list[int]] | None:
    """One example as ``input_ids``/``labels``, supervision on the answer only.

    Public because the subspace reference corpus encodes its instruction data
    through this same function. That is not convenience: the reference Gram and
    the task Gram must be gradients of the same shape of objective, so the
    supervision placement and the truncation rule have to be identical rather
    than merely similar.

    Returns None when the row keeps no supervised token, which only happens
    under ``prompt_truncation="right"``.
    """

    prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    eos_id = tokenizer.eos_token_id
    target_ids = list(answer_ids) + ([eos_id] if eos_id is not None else [])

    if prompt_truncation == "left":
        # Reserve the answer's room first, then keep the tail of the prompt: the
        # instruction and the question sit at the end, the document at the start.
        budget = max_length - len(target_ids)
        if budget < 1:
            # The answer alone fills the budget; cut it from the right, which is
            # where the EOS is, so the EOS is dropped exactly as the paper says.
            prompt_ids = prompt_ids[:1] if prompt_ids else []
            target_ids = target_ids[: max_length - len(prompt_ids)]
        else:
            prompt_ids = prompt_ids[-budget:]
    else:
        total = len(prompt_ids) + len(target_ids)
        if total > max_length:
            keep = max_length - len(prompt_ids)
            target_ids = target_ids[: max(0, keep)]
            prompt_ids = prompt_ids[:max_length]

    if not target_ids:
        return None

    input_ids = list(prompt_ids) + list(target_ids)
    labels = [-100] * len(prompt_ids) + list(target_ids)
    return {"input_ids": input_ids, "labels": labels}


def build_trace_tokenized_loader(
    *,
    task_data: TraceTaskData,
    tokenizer: Any,
    batch_size: int,
    num_workers: int = 0,
    max_length: int = 512,
    shuffle: bool = False,
    prompt_truncation: str = "left",
    seed: int = 42,
) -> NLITokenizedData:
    """A causal-LM loader over one TRACE split.

    Returns the same ``NLITokenizedData`` container the NLI path uses, with an
    empty ``mask_class``, so the training loop needs no new type. Batches carry
    ``input_ids``, ``attention_mask`` and ``labels``, which is what
    ``model(**batch)`` wants for a causal LM.
    """

    mode = str(prompt_truncation).strip().lower()
    if mode not in {"left", "right"}:
        raise ValueError("prompt_truncation must be 'left' or 'right'")

    features: list[dict[str, list[int]]] = []
    dropped = 0
    truncated = 0
    for prompt, answer in zip(task_data.prompts, task_data.answers, strict=True):
        encoded = encode_prompt_response(
            prompt=prompt, answer=answer, tokenizer=tokenizer,
            max_length=int(max_length), prompt_truncation=mode,
        )
        if encoded is None:
            dropped += 1
            continue
        if len(encoded["input_ids"]) >= int(max_length):
            truncated += 1
        features.append(encoded)

    if not features:
        raise ValueError(
            f"[{task_data.task}] every example was dropped by truncation at "
            f"max_length={max_length}; raise it or use prompt_truncation='left'"
        )

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise RuntimeError(
            "the tokenizer has neither a pad nor an eos token, so batches cannot "
            "be padded"
        )

    def collate(rows: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        # Dynamic padding, as the paper specifies: pad to the batch's longest
        # row rather than to max_length.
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

    loader = DataLoader(
        _TraceDataset(features),
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        collate_fn=collate,
        drop_last=False,
        generator=torch.Generator().manual_seed(int(seed)) if shuffle else None,
    )
    meta = dict(task_data.meta)
    meta.update({
        "num_features": len(features),
        "num_dropped": dropped,
        "num_truncated": truncated,
        "max_length": int(max_length),
        "prompt_truncation": mode,
    })
    return NLITokenizedData(task=task_data.task, loader=loader, mask_class=[], meta=meta)


def trace_epochs(tasks: Sequence[str] | None = None) -> dict[str, int]:
    """The paper's per-task epoch counts, for the tasks asked for."""

    names = [canonical_task(t) for t in (tasks or TRACE_TASKS)]
    return {name: TRACE_EPOCHS[name] for name in names}


_encode = encode_prompt_response
