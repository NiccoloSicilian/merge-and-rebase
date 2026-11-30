"""TRACE as causal-LM data, and the LM-loss reference objective.

Two additions with one thing in common: both exist so a decoder-only LM is
measured by its own loss rather than by a surrogate built for vision.

The loader's contract is supervision placement -- the prompt must contribute no
target, the answer must contribute all of them -- because a sign error there is
invisible in the loss curve and fatal in the task vector.

`causal_reference_objective` replaces the `r^T h(x)` probe. The probe's
gradient is zero-mean, so `A_ref`'s expectation does not depend on the Gram's
aggregation width while `A_task`'s does; a real loss on both sides removes that
asymmetry. What is tested here is the narrow mechanical claim: padding must not
enter the targets.
"""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402


def _stub_datasets() -> None:
    """`datasets` is imported at package-import time by the vision loaders.

    These tests touch neither, so a stub keeps them runnable without the data
    extra installed. Harmless when the real package is present.
    """

    if "datasets" in sys.modules:
        return
    try:
        import datasets  # noqa: F401
        return
    except ImportError:
        pass
    stub = types.ModuleType("datasets")
    for name in ("ClassLabel", "DatasetDict", "Features", "Dataset", "Value", "Image"):
        setattr(stub, name, type(name, (), {}))
    stub.load_dataset = lambda *a, **k: None
    stub.load_from_disk = lambda *a, **k: None
    sys.modules["datasets"] = stub


_stub_datasets()

from merge_and_rebase.data import trace_loaders as tl  # noqa: E402
from merge_and_rebase.finetune import subspace_text as st  # noqa: E402


class _Tokenizer:
    """One token per character, so token counts are readable in assertions."""

    eos_token_id = 2
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=True):
        ids = [ord(c) % 90 + 10 for c in text]
        return {"input_ids": ([1] + ids) if add_special_tokens else ids}


class TaskNames(unittest.TestCase):
    def test_the_seven_tasks_and_their_epochs(self) -> None:
        self.assertEqual(len(tl.TRACE_TASKS), 7)
        self.assertNotIn("Py150", tl.TRACE_TASKS)
        # SMAT appendix A, following MergOPT.
        self.assertEqual(
            tl.trace_epochs(),
            {
                "C-STANCE": 5, "FOMC": 3, "MeetingBank": 7, "ScienceQA": 3,
                "NumGLUE-cm": 5, "NumGLUE-ds": 5, "20Minuten": 7,
            },
        )

    def test_names_resolve_however_they_are_spelled(self) -> None:
        for spelling in ("cstance", "C_STANCE", "c-stance", " C-STANCE "):
            self.assertEqual(tl.canonical_task(spelling), "C-STANCE")
        with self.assertRaises(ValueError):
            tl.canonical_task("Py150")

    def test_repository_split_names_map_onto_trace_splits(self) -> None:
        # dev selects the merging coefficient, eval is reported.
        self.assertEqual(tl.canonical_split("validation"), "dev")
        self.assertEqual(tl.canonical_split("test"), "eval")


class SupervisionPlacement(unittest.TestCase):
    """The prompt must be masked out and the answer must not be."""

    def setUp(self) -> None:
        self.tok = _Tokenizer()

    def test_only_the_answer_and_its_eos_are_supervised(self) -> None:
        encoded = tl._encode(
            prompt="PROMPT", answer="ANS", tokenizer=self.tok,
            max_length=64, prompt_truncation="left",
        )
        ids, labels = encoded["input_ids"], encoded["labels"]
        self.assertEqual(len(ids), len(labels))
        supervised = [value for value in labels if value != -100]
        # "ANS" plus EOS, and they are the final tokens of the sequence.
        self.assertEqual(len(supervised), 4)
        self.assertEqual(supervised, ids[-4:])
        self.assertEqual(labels[-1], self.tok.eos_token_id)
        self.assertTrue(all(value == -100 for value in labels[:-4]))

    def test_left_truncation_keeps_the_whole_answer(self) -> None:
        # A MeetingBank-shaped row: the prompt alone far exceeds the budget.
        encoded = tl._encode(
            prompt="X" * 500, answer="ANS", tokenizer=self.tok,
            max_length=16, prompt_truncation="left",
        )
        self.assertEqual(len(encoded["input_ids"]), 16)
        supervised = [value for value in encoded["labels"] if value != -100]
        self.assertEqual(len(supervised), 4, "the answer must survive truncation")

    def test_right_truncation_drops_rows_with_no_target(self) -> None:
        # The paper's literal reading. Such a row would otherwise produce a
        # loss over zero supervised tokens, which is NaN rather than zero.
        encoded = tl._encode(
            prompt="X" * 500, answer="ANS", tokenizer=self.tok,
            max_length=16, prompt_truncation="right",
        )
        self.assertIsNone(encoded)


class Batching(unittest.TestCase):
    def test_padding_is_dynamic_and_never_supervised(self) -> None:
        data = tl.TraceTaskData(
            task="FOMC",
            prompts=["AAAAAAAA", "BB"],
            answers=["hawkish", "no"],
            meta={"task": "FOMC", "metric": "accuracy"},
        )
        out = tl.build_trace_tokenized_loader(
            task_data=data, tokenizer=_Tokenizer(), batch_size=2, max_length=64,
        )
        batch = next(iter(out.loader))
        self.assertEqual(set(batch), {"input_ids", "attention_mask", "labels"})
        width = batch["input_ids"].shape[1]
        # Padded to the longer row, not to max_length.
        self.assertLess(width, 64)
        pads = batch["attention_mask"] == 0
        self.assertTrue(bool((batch["labels"][pads] == -100).all()))
        self.assertTrue(bool(pads.any()), "the shorter row should be padded")

    def test_container_matches_the_nli_path(self) -> None:
        # The training loop reads `.loader` and `.meta`; reusing the container
        # is what keeps the loop free of a second code path.
        data = tl.TraceTaskData(
            task="FOMC", prompts=["AA"], answers=["x"],
            meta={"task": "FOMC", "metric": "accuracy"},
        )
        out = tl.build_trace_tokenized_loader(
            task_data=data, tokenizer=_Tokenizer(), batch_size=1, max_length=32,
        )
        self.assertEqual(out.task, "FOMC")
        self.assertEqual(out.mask_class, [])
        self.assertEqual(out.meta["metric"], "accuracy")
        self.assertEqual(out.meta["num_dropped"], 0)


class ReferenceObjective(unittest.TestCase):
    def test_probe_remains_the_default(self) -> None:
        # The T5 arm must be unaffected by this change.
        self.assertEqual(st.validate({})["reference_objective"], "probe")

    def test_lm_loss_is_accepted_and_typos_are_not(self) -> None:
        self.assertEqual(
            st.validate({"reference_objective": "lm_loss"})["reference_objective"],
            "lm_loss",
        )
        with self.assertRaises(ValueError):
            st.validate({"reference_objective": "lm-loss"})

    def test_padding_is_excluded_from_the_reference_targets(self) -> None:
        """A pad token's loss is not generic text modelling.

        The check is behavioural: changing only the padded positions must not
        change the objective.
        """

        seen: dict[str, torch.Tensor] = {}

        class _LM(nn.Module):
            def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
                seen["labels"] = labels.clone()
                hidden = input_ids.float().unsqueeze(-1)
                return types.SimpleNamespace(loss=hidden.sum(), logits=hidden)

        model = _LM()
        mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]])
        batch = {"input_ids": torch.tensor([[5, 6, 9, 9], [7, 8, 3, 9]]), "attention_mask": mask}
        st.causal_reference_objective(model, batch, torch.device("cpu"))

        labels = seen["labels"]
        self.assertTrue(bool((labels[mask == 0] == -100).all()))
        self.assertTrue(bool((labels[mask == 1] == batch["input_ids"][mask == 1]).all()))


if __name__ == "__main__":
    unittest.main()


class _FakeHFDataset:
    """The slice of the `datasets` API the reference loader touches."""

    def __init__(self, columns: dict[str, list]) -> None:
        self.columns = columns

    @property
    def column_names(self) -> list[str]:
        return list(self.columns)

    def __len__(self) -> int:
        return len(next(iter(self.columns.values())))

    def __getitem__(self, key: str) -> list:
        return self.columns[key]

    def shuffle(self, seed: int = 0) -> "_FakeHFDataset":
        return self

    def select(self, indices) -> "_FakeHFDataset":
        keep = list(indices)
        return _FakeHFDataset({k: [v[i] for i in keep] for k, v in self.columns.items()})

    def filter(self, predicate) -> "_FakeHFDataset":
        keep = [
            i for i in range(len(self))
            if predicate({k: v[i] for k, v in self.columns.items()})
        ]
        return _FakeHFDataset({k: [v[i] for i in keep] for k, v in self.columns.items()})


def _aya_like(n: int = 6) -> _FakeHFDataset:
    return _FakeHFDataset({
        "inputs": [f"question {i}" for i in range(n)],
        "targets": [f"answer {i}" for i in range(n)],
        "language": ["English", "Chinese", "German"] * (n // 3),
    })


class InstructionReference(unittest.TestCase):
    """The reference corpus must exercise the same mode as the task.

    A continuation corpus leaves everything the experts share -- instruction
    following, answer formatting -- out of `A_ref`, so it is never suppressed
    and is therefore selected, and every expert picks the same subspace.
    """

    def _settings(self, **overrides):
        base = st.validate({"reference_objective": "lm_loss", "max_length": 64})
        base.update(overrides)
        return base

    def test_aya_columns_are_recognised(self) -> None:
        self.assertIn(("inputs", "targets"), st._INSTRUCTION_COLUMNS)

    def test_rows_are_supervised_on_the_response_only(self) -> None:
        loader = st._instruction_reference_loader(
            data=_aya_like(), name="aya", split="train", pair=("inputs", "targets"),
            settings=self._settings(), tokenizer=_Tokenizer(), batch_size=2,
            seed=0, log=lambda _m: None,
        )
        batch = next(iter(loader))
        # The objective reads these labels rather than deriving them, which is
        # what keeps the reference from degrading into plain continuation.
        self.assertIn("labels", batch)
        supervised = batch["labels"] != -100
        self.assertTrue(bool(supervised.any()))
        # The prompt side is never a target.
        self.assertFalse(bool(supervised[:, 0].any()))

    def test_language_filter_selects_and_reports(self) -> None:
        loader = st._instruction_reference_loader(
            data=_aya_like(6), name="aya", split="train", pair=("inputs", "targets"),
            settings=self._settings(reference_languages=("german",)),
            tokenizer=_Tokenizer(), batch_size=1, seed=0, log=lambda _m: None,
        )
        self.assertEqual(len(loader.dataset), 2)

    def test_language_filter_without_a_language_column_is_an_error(self) -> None:
        data = _FakeHFDataset({"inputs": ["a"], "targets": ["b"]})
        with self.assertRaises(RuntimeError):
            st._instruction_reference_loader(
                data=data, name="x", split="train", pair=("inputs", "targets"),
                settings=self._settings(reference_languages=("german",)),
                tokenizer=_Tokenizer(), batch_size=1, seed=0, log=lambda _m: None,
            )

    def test_supplied_labels_are_used_verbatim(self) -> None:
        seen: dict[str, torch.Tensor] = {}

        class _LM(nn.Module):
            def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
                seen["labels"] = labels.clone()
                return types.SimpleNamespace(loss=input_ids.float().sum(), logits=None)

        batch = {
            "input_ids": torch.tensor([[5, 6, 7, 8]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1]]),
            "labels": torch.tensor([[-100, -100, 7, 8]]),
        }
        st.causal_reference_objective(_LM(), batch, torch.device("cpu"))
        self.assertTrue(bool((seen["labels"] == batch["labels"]).all()))


class WikitextPathUnchanged(unittest.TestCase):
    def test_the_probe_is_still_the_default_and_wikitext_still_the_default_corpus(self) -> None:
        values = st.validate({})
        self.assertEqual(values["reference_objective"], "probe")
        self.assertEqual(values["reference_dataset"], "wikitext")
        self.assertEqual(values["reference_languages"], ())

    def test_a_plain_text_corpus_is_not_mistaken_for_instructions(self) -> None:
        plain = _FakeHFDataset({"text": ["a" * 64, "b" * 64]})
        pair = next(
            (
                (p, r) for p, r in st._INSTRUCTION_COLUMNS
                if p in plain.column_names and r in plain.column_names
            ),
            None,
        )
        self.assertIsNone(pair, "wikitext must fall through to the text branch")
