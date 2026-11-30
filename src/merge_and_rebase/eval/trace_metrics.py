"""Scoring for the seven TRACE tasks, on the 0-100 scale the papers report.

Five tasks are scored by accuracy, MeetingBank by ROUGE-L and 20Minuten by
SARI, following TRACE (Wang et al., 2023) and the setup SMAT reports against.

Accuracy is not string equality. The gold answers are shaped by the prompt, and
each shape needs its own reading:

- ``C-STANCE`` and ``FOMC`` answer with a bare letter, ``"A"``.
- ``ScienceQA`` answers with the letter and then its reasoning, ``"C\\n..."``,
  so only the first line carries the decision.
- ``NumGLUE-cm`` and ``NumGLUE-ds`` answer with a number, ``"1600"``, where
  ``1600``, ``1600.0`` and ``1,600`` are the same answer and a string compare
  would call two of them wrong.

A generative model also does not stop where the gold stops: asked for a letter
it may produce ``"A. supports"`` or ``"The answer is A"``. The extractors below
therefore read a decision out of the generation rather than demanding that the
generation be the decision.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence

from ..data.trace_loaders import TRACE_METRICS, canonical_task


# Tasks whose answer is one of a small set of letters, and the letters allowed.
_LETTER_TASKS: dict[str, tuple[str, ...]] = {
    "C-STANCE": ("A", "B", "C"),
    "FOMC": ("A", "B", "C"),
    "ScienceQA": tuple("ABCDEFGH"),
}
_NUMBER_TASKS: frozenset[str] = frozenset({"NumGLUE-cm", "NumGLUE-ds"})

# "Paragraph:\n<source>\n\nSimplification:" is how the 20Minuten prompt is laid
# out; SARI needs that source, and it is the only place it exists.
_SOURCE_MARKERS: tuple[tuple[str, str], ...] = (
    ("Paragraph:", "Simplification:"),
    ("Text:", "Summary:"),
)

_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)*")
_WORD = re.compile(r"\w+", re.UNICODE)


# ── extraction ─────────────────────────────────────────────────────────────


# Explicit commitments, tried in order and searched over the whole generation.
# Mirrors the cascade SMAT's `extract_label` uses, so a model that writes
# "the final answer is A" or the Chinese "答案是A" is credited rather than
# scored zero -- the strict first-line-only rule scored the PRETRAINED model at
# 0.45% on C-STANCE, below chance, because it writes prose instead of a letter.
_LETTER_CASCADE: tuple[str, ...] = (
    r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*[\(\[]?\s*({L})\b",
    r"(?:choose|select|option)\s*[\(\[]?\s*({L})\b",
    r"(?:答案|选择|选项|态度|选)\s*(?:是|为|:|：)?\s*[\(\[]?\s*({L})\b",
    r"[\(\[]\s*({L})\s*[\)\]]",
)


def extract_letter(text: str, allowed: Sequence[str]) -> str | None:
    """The choice a generation commits to, or None.

    The explicit forms above are unambiguous, so they are searched over the
    whole generation. The bare-letter fallback is restricted to the first line:
    ScienceQA's gold is ``"C\n<reasoning>"`` and that reasoning names every
    other option, so a whole-text bare-letter search would read the wrong one.
    """

    body = text.strip()
    if not body:
        return None
    letters = "".join(allowed)
    upper = body.upper()
    for pattern in _LETTER_CASCADE:
        match = re.search(pattern.format(L=f"[{letters}]"), upper)
        if match:
            return match.group(1)
    # Last resort: the first standalone allowed letter, first line only.
    first = upper.splitlines()[0]
    for match in re.finditer(r"(?<![A-Z0-9])([A-Z])(?![A-Z0-9])", first):
        if match.group(1) in allowed:
            return match.group(1)
    return None


def extract_number(text: str) -> float | None:
    """The first number in the generation, thousands separators resolved.

    ``1,600`` is one number and ``1.5`` is another; the ambiguity is settled by
    treating a comma as a separator only when it groups three digits.
    """

    body = text.strip()
    explicit = re.search(
        r"(?:final\s+answer|answer|答案)\s*(?:is|:|=|是|为)?\s*(-?\d[\d.,]*)",
        body, re.IGNORECASE,
    )
    match = explicit if explicit else _NUMBER.search(body)
    if match is None:
        return None
    raw = match.group(1) if match.lastindex else match.group(0)
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+", raw):
        raw = raw.replace(",", "")
    else:
        raw = raw.replace(",", ".")
    try:
        return float(raw)
    except ValueError:
        return None


def extract_source(prompt: str) -> str:
    """The passage a 20Minuten prompt asks about, for SARI.

    Falls back to the whole prompt when no marker pair matches, which scores
    something rather than crashing but is worth noticing: SARI compares the
    output against the source, so an instruction-polluted source shifts it.
    """

    for start, end in _SOURCE_MARKERS:
        if start in prompt:
            body = prompt.split(start, 1)[1]
            if end in body:
                body = body.rsplit(end, 1)[0]
            return body.strip()
    return prompt.strip()


def tokenize(text: str) -> list[str]:
    """Lowercased word tokens, Unicode-aware so German keeps its umlauts."""

    return _WORD.findall(text.lower())


# ── metrics ────────────────────────────────────────────────────────────────


def accuracy(task: str, predictions: Sequence[str], golds: Sequence[str]) -> float:
    """Fraction of generations that commit to the gold answer, as 0-100.

    A generation that commits to nothing readable counts as wrong, which is the
    honest treatment: the task asked for a decision and none was given.
    """

    name = canonical_task(task)
    if len(predictions) != len(golds):
        raise ValueError(f"{len(predictions)} predictions against {len(golds)} golds")
    if not golds:
        return float("nan")

    correct = 0
    for prediction, gold in zip(predictions, golds, strict=True):
        if name in _NUMBER_TASKS:
            got, want = extract_number(prediction), extract_number(gold)
            if want is not None and got is not None and abs(got - want) < 1e-6:
                correct += 1
        elif name in _LETTER_TASKS:
            allowed = _LETTER_TASKS[name]
            got, want = extract_letter(prediction, allowed), extract_letter(gold, allowed)
            if want is not None and got == want:
                correct += 1
        else:
            if tokenize(prediction) == tokenize(gold):
                correct += 1
    return 100.0 * correct / len(golds)


def _lcs(a: Sequence[str], b: Sequence[str]) -> int:
    """Length of the longest common subsequence, two rows of DP."""

    if not a or not b:
        return 0
    previous = [0] * (len(b) + 1)
    for token in a:
        current = [0]
        for index, other in enumerate(b):
            current.append(
                previous[index] + 1 if token == other
                else max(current[index], previous[index + 1])
            )
        previous = current
    return previous[-1]


def _lcs_hits(reference: Sequence[str], candidate: Sequence[str]) -> set[int]:
    """Indices of ``reference`` that take part in an LCS with ``candidate``."""

    if not reference or not candidate:
        return set()
    rows, columns = len(reference), len(candidate)
    table = [[0] * (columns + 1) for _ in range(rows + 1)]
    for i in range(rows - 1, -1, -1):
        for j in range(columns - 1, -1, -1):
            table[i][j] = (
                table[i + 1][j + 1] + 1 if reference[i] == candidate[j]
                else max(table[i + 1][j], table[i][j + 1])
            )
    hits: set[int] = set()
    i = j = 0
    while i < rows and j < columns:
        if reference[i] == candidate[j]:
            hits.add(i)
            i, j = i + 1, j + 1
        elif table[i + 1][j] >= table[i][j + 1]:
            i += 1
        else:
            j += 1
    return hits


def _sentences(text: str) -> list[str]:
    """Split on sentence enders, as SMAT's ROUGE does."""

    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [part for part in parts if part.strip()]


def rouge_lsum(prediction: str, reference: str) -> float:
    """Summary-level ROUGE-L (Lin, 2004), as 0-100.

    The variant SMAT reports and the one the summarization literature means by
    "ROUGE-L". It takes the union of the per-sentence LCS hits rather than one
    LCS over the whole text, which forgives a summary for putting the same
    content in a different sentence order. On a 2-4 sentence summary it scores
    several points above plain ROUGE-L, so mixing the two across papers is not
    a comparison.
    """

    reference_sentences = [tokenize(s) for s in _sentences(reference)]
    candidate_sentences = [tokenize(s) for s in _sentences(prediction)]
    reference_sentences = [s for s in reference_sentences if s]
    candidate_sentences = [s for s in candidate_sentences if s]
    if not reference_sentences or not candidate_sentences:
        return 0.0

    union = 0
    for sentence in reference_sentences:
        hits: set[int] = set()
        for candidate in candidate_sentences:
            hits |= _lcs_hits(sentence, candidate)
        union += len(hits)
    if union == 0:
        return 0.0

    reference_length = sum(len(s) for s in reference_sentences)
    candidate_length = sum(len(s) for s in candidate_sentences)
    precision = union / candidate_length
    recall = union / reference_length
    return 100.0 * 2 * precision * recall / (precision + recall)


def rouge_l(prediction: str, reference: str) -> float:
    """LCS-based F1, as 0-100.

    The summarization metric: it rewards covering the reference's content in
    its order without demanding contiguity, which is what a paraphrased summary
    does.
    """

    predicted, referenced = tokenize(prediction), tokenize(reference)
    if not predicted or not referenced:
        return 0.0
    common = _lcs(predicted, referenced)
    if common == 0:
        return 0.0
    precision = common / len(predicted)
    recall = common / len(referenced)
    return 100.0 * 2 * precision * recall / (precision + recall)


_PUNCT_13A = re.compile(r"([\u2000-\u206F\u2E00-\u2E7F\\'!\"#$%&()*+,\-./:;<=>?@\[\]^_`{|}~])")


def tokenize_13a(text: str) -> list[str]:
    """sacrebleu's ``13a``: punctuation split off, lowercased, whitespace split.

    What SMAT's SARI uses. A ``\\w+`` split silently merges "Wort." into one
    token and drops the period entirely, which shifts every add/keep/delete
    count SARI is built from.
    """

    spaced = _PUNCT_13A.sub(r" \1 ", text.replace("\n", " "))
    return spaced.lower().split()


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _f1(precision: float, recall: float) -> float:
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def sari(source: str, prediction: str, references: Sequence[str], order: int = 4) -> float:
    """SARI (Xu et al., 2016) over n-grams 1..``order``, as 0-100.

    Text simplification cannot be scored by overlap with the reference alone,
    because copying the source already overlaps heavily. SARI scores the three
    edits separately -- what was added, what was kept, what was deleted -- so a
    system that changes nothing is penalised even though it matches the source
    perfectly.

    The average of F1(add), F1(keep) and precision(delete); deletion uses
    precision only, since recall there punishes a system for keeping content
    that some reference also kept.
    """

    source_tokens = tokenize_13a(source)
    predicted = tokenize_13a(prediction)
    reference_lists = [tokenize_13a(reference) for reference in references]
    if not reference_lists:
        raise ValueError("SARI needs at least one reference")

    scores: list[float] = []
    for n in range(1, order + 1):
        s = _ngrams(source_tokens, n)
        c = _ngrams(predicted, n)
        # Reference n-grams, counted as the fraction of references containing
        # them, which is how SARI weights multi-reference agreement.
        r = Counter()
        for tokens in reference_lists:
            for gram in set(_ngrams(tokens, n)):
                r[gram] += 1
        total = len(reference_lists)

        add_c = {g for g in c if g not in s}
        add_r = {g for g in r if g not in s}
        add_hit = add_c & add_r
        add = _f1(
            len(add_hit) / len(add_c) if add_c else 0.0,
            len(add_hit) / len(add_r) if add_r else 0.0,
        )

        keep_precision_num = keep_precision_den = 0.0
        keep_recall_num = keep_recall_den = 0.0
        delete_precision_num = delete_precision_den = 0.0
        for gram, count in s.items():
            reference_weight = r.get(gram, 0) / total
            kept = min(count, c.get(gram, 0))
            keep_precision_num += min(kept, count * reference_weight)
            keep_precision_den += kept
            keep_recall_num += min(kept, count * reference_weight)
            keep_recall_den += count * reference_weight
            deleted = max(0, count - c.get(gram, 0))
            delete_precision_num += min(deleted, count * (1 - reference_weight))
            delete_precision_den += deleted
        keep = _f1(
            keep_precision_num / keep_precision_den if keep_precision_den else 0.0,
            keep_recall_num / keep_recall_den if keep_recall_den else 0.0,
        )
        delete = delete_precision_num / delete_precision_den if delete_precision_den else 0.0

        scores.append((add + keep + delete) / 3)
    return 100.0 * sum(scores) / len(scores)


# ── dispatch ───────────────────────────────────────────────────────────────


def score_task(
    *,
    task: str,
    predictions: Sequence[str],
    golds: Sequence[str],
    prompts: Sequence[str] | None = None,
) -> float:
    """The one metric this task is reported with, as 0-100.

    ``prompts`` is required only for SARI, which needs the source passage.
    """

    name = canonical_task(task)
    metric = TRACE_METRICS[name]
    if metric == "accuracy":
        return accuracy(name, predictions, golds)
    if metric == "rouge_l":
        if not golds:
            return float("nan")
        return sum(
            rouge_lsum(prediction, gold)
            for prediction, gold in zip(predictions, golds, strict=True)
        ) / len(golds)
    if metric == "sari":
        if prompts is None:
            raise ValueError(f"{name} is scored with SARI, which needs the prompts")
        if not golds:
            return float("nan")
        return sum(
            sari(extract_source(prompt), prediction, [gold])
            for prompt, prediction, gold in zip(prompts, predictions, golds, strict=True)
        ) / len(golds)
    raise ValueError(f"unknown metric {metric!r} for task {name}")


def mean_score(scores: Iterable[float]) -> float:
    """The suite average the papers report, over whatever tasks were run."""

    values = [value for value in scores if value == value]  # drop NaN
    return sum(values) / len(values) if values else float("nan")
