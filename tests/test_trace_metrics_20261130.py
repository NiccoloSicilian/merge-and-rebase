"""Scoring the seven TRACE tasks.

The subject here is extraction, not arithmetic. A generative model asked for a
letter does not emit a letter: it emits ``"A. supports"``, or the letter
followed by three paragraphs of reasoning that name every other option. Score
by string equality and a correct model reads as wrong, which would make the
whole TRACE comparison meaningless in a way no test of the metric formulas
would catch.

Gold shapes are taken from the released split, not invented.
"""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _stub_datasets() -> None:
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
    sys.modules["datasets"] = stub


_stub_datasets()

from merge_and_rebase.eval import trace_metrics as tm  # noqa: E402


class LetterExtraction(unittest.TestCase):
    def test_a_bare_letter_and_its_decorations(self) -> None:
        for text in ("A", "A.", " a ", "A. 支持", "The answer is A", "A\nbecause ..."):
            self.assertEqual(tm.extract_letter(text, ("A", "B", "C")), "A", text)

    def test_only_the_first_line_decides(self) -> None:
        # The real ScienceQA gold: the letter, then reasoning that names the
        # other options. Reading past the first line would pick up B.
        gold = "C\nChiasmus is an expression in which ...\nAn oxymoron is B ..."
        self.assertEqual(tm.extract_letter(gold, tuple("ABCDEFGH")), "C")

    def test_a_letter_inside_a_word_is_not_a_choice(self) -> None:
        self.assertIsNone(tm.extract_letter("Antebellum zeigt", ("A", "B", "C")))

    def test_nothing_committed_reads_as_nothing(self) -> None:
        self.assertIsNone(tm.extract_letter("", ("A", "B", "C")))
        self.assertIsNone(tm.extract_letter("I am not sure", ("A", "B", "C")))


class NumberExtraction(unittest.TestCase):
    def test_the_same_number_written_three_ways(self) -> None:
        for text in ("1600", "1,600", "1600.0", "The answer is 1600 grams"):
            self.assertAlmostEqual(tm.extract_number(text), 1600.0, msg=text)

    def test_a_decimal_comma_is_not_a_thousands_separator(self) -> None:
        self.assertAlmostEqual(tm.extract_number("1,5"), 1.5)

    def test_no_number_reads_as_nothing(self) -> None:
        self.assertIsNone(tm.extract_number("I cannot compute this"))


class Accuracy(unittest.TestCase):
    def test_letters_are_scored_on_the_decision_not_the_string(self) -> None:
        score = tm.accuracy(
            "C-STANCE",
            ["A", "B", "A. 支持", "answer: C"],
            ["A", "A", "A", "C"],
        )
        self.assertAlmostEqual(score, 75.0)

    def test_an_unreadable_generation_is_wrong_not_skipped(self) -> None:
        # The task asked for a decision and none was given; dropping the row
        # would quietly score the model on the subset it answered.
        self.assertAlmostEqual(tm.accuracy("FOMC", ["hmm"], ["A"]), 0.0)

    def test_numbers_tolerate_formatting(self) -> None:
        score = tm.accuracy(
            "NumGLUE-ds",
            ["1600", "1,600", "1600.0", "54 grams", "none"],
            ["1600", "1600", "1600", "54", "7"],
        )
        self.assertAlmostEqual(score, 80.0)


class RougeL(unittest.TestCase):
    def test_bounds(self) -> None:
        self.assertAlmostEqual(tm.rouge_l("the cat sat", "the cat sat"), 100.0)
        self.assertAlmostEqual(tm.rouge_l("alpha beta", "the cat sat"), 0.0)

    def test_subsequence_need_not_be_contiguous(self) -> None:
        # "the cat on the mat" keeps the reference's order while dropping a
        # word, which is what a paraphrased summary does.
        self.assertGreater(tm.rouge_l("the cat on the mat", "the cat sat on the mat"), 85.0)

    def test_empty_prediction_scores_zero_rather_than_dividing_by_zero(self) -> None:
        self.assertAlmostEqual(tm.rouge_l("", "the cat sat"), 0.0)


class Sari(unittest.TestCase):
    SOURCE = "die gegenwart macht angst und die zukunft haengt davon ab dass wir analysieren"
    REFERENCE = "die zukunft haengt von analyse ab"

    def test_copying_the_source_is_punished(self) -> None:
        """The property ROUGE lacks, and the reason SARI exists here.

        A system that returns the input unchanged overlaps the source
        perfectly, so an overlap metric would reward it. Simplification has to
        score the edits.
        """

        copied = tm.sari(self.SOURCE, self.SOURCE, [self.REFERENCE])
        matched = tm.sari(self.SOURCE, self.REFERENCE, [self.REFERENCE])
        self.assertLess(copied, 20.0)
        self.assertGreater(matched, 80.0)
        self.assertLess(copied, matched)

    def test_unrelated_output_lands_between(self) -> None:
        garbage = tm.sari(self.SOURCE, "foo bar baz", [self.REFERENCE])
        self.assertLess(garbage, tm.sari(self.SOURCE, self.REFERENCE, [self.REFERENCE]))

    def test_a_reference_is_required(self) -> None:
        with self.assertRaises(ValueError):
            tm.sari(self.SOURCE, "x", [])


class SourceExtraction(unittest.TestCase):
    def test_the_20minuten_layout(self) -> None:
        prompt = (
            "Provide a simplified version of the following paragraph in German.\n\n"
            "Paragraph:\nDER TEXT HIER\n\nSimplification:"
        )
        self.assertEqual(tm.extract_source(prompt), "DER TEXT HIER")

    def test_an_unrecognised_layout_falls_back_to_the_whole_prompt(self) -> None:
        # Scores something rather than crashing, but SARI compares against the
        # source, so instruction text left in it shifts the number.
        self.assertEqual(tm.extract_source("no markers here"), "no markers here")


class Dispatch(unittest.TestCase):
    def test_each_task_gets_its_own_metric(self) -> None:
        self.assertAlmostEqual(
            tm.score_task(task="FOMC", predictions=["A"], golds=["A"]), 100.0
        )
        self.assertAlmostEqual(
            tm.score_task(task="MeetingBank", predictions=["a b c"], golds=["a b c"]), 100.0
        )

    def test_sari_refuses_to_run_without_the_prompts(self) -> None:
        with self.assertRaises(ValueError):
            tm.score_task(task="20Minuten", predictions=["x"], golds=["y"])

    def test_the_suite_average_ignores_tasks_that_did_not_run(self) -> None:
        self.assertAlmostEqual(tm.mean_score([50.0, 100.0, float("nan")]), 75.0)


if __name__ == "__main__":
    unittest.main()


class AlignedWithSmat(unittest.TestCase):
    """The scorer must match SMAT's, or the numbers are not comparable.

    Their `smat/eval/metrics.py` differs from a naive implementation in three
    ways that each move scores by points, and a cross-paper table built on two
    different scorers measures the scorers as much as the methods.
    """

    def test_rouge_is_summary_level(self) -> None:
        """Lsum unions per-sentence LCS; plain ROUGE-L does not.

        Reordering two sentences leaves the content identical, which a
        summarization metric should forgive and a single global LCS does not.
        """

        a = "The council approved the contract. Funding was increased."
        b = "Funding was increased. The council approved the contract."
        self.assertAlmostEqual(tm.rouge_lsum(a, b), 100.0)
        self.assertLess(tm.rouge_l(a, b), 70.0)

    def test_meetingbank_dispatches_to_lsum(self) -> None:
        a = "The council approved the contract. Funding was increased."
        b = "Funding was increased. The council approved the contract."
        self.assertAlmostEqual(
            tm.score_task(task="MeetingBank", predictions=[a], golds=[b]), 100.0
        )

    def test_explicit_commitments_are_credited(self) -> None:
        """The strict first-line rule scored the pretrained model below chance.

        A model that answers in prose -- English or Chinese -- has committed to
        a choice, and refusing to read it measures format compliance rather
        than the task.
        """

        for text, want in (
            ("the final answer is B", "B"),
            ("Answer: C", "C"),
            ("I would choose B here", "B"),
            ("答案是C", "C"),
            ("我认为态度是A", "A"),
            ("(B)", "B"),
        ):
            self.assertEqual(tm.extract_letter(text, ("A", "B", "C")), want, text)

    def test_the_bare_letter_fallback_stays_on_the_first_line(self) -> None:
        # ScienceQA's gold is "C\n<reasoning>" and the reasoning names the
        # other options; a whole-text bare-letter search reads the wrong one.
        gold = "C\nChiasmus is ...\nAn oxymoron is B ..."
        self.assertEqual(tm.extract_letter(gold, tuple("ABCDEFGH")), "C")

    def test_sari_uses_13a_tokenisation(self) -> None:
        # Punctuation is split off rather than dropped, which changes every
        # add/keep/delete count SARI is built from.
        self.assertEqual(
            tm.tokenize_13a("Der Film, 2020: gut!"),
            ["der", "film", ",", "2020", ":", "gut", "!"],
        )

    def test_numbers_may_be_announced(self) -> None:
        self.assertAlmostEqual(tm.extract_number("the answer is 1,600 grams"), 1600.0)
