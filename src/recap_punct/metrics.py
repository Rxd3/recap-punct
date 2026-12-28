"""F1 scores with confidence intervals that resample whole videos.

Utterances of one video are not independent, so the bootstrap draws videos, not utterances. Two
systems are compared on the same draws, which makes the interval of their difference a paired one.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .data import Example
from .labels import CASE_LABELS, PUNCT_LABELS, WordLabel

Predictions = Sequence[Sequence[WordLabel]]


@dataclass(frozen=True)
class View:
    """Which positions are scored, on which label, and which classes the macro F1 averages."""

    name: str
    field: str
    classes: tuple[str, ...]
    keep: Callable[[Example, int], bool]

    @property
    def labels(self) -> tuple[str, ...]:
        return PUNCT_LABELS if self.field == "punct" else CASE_LABELS


# Every utterance ends in a full stop or question mark, so its last word is easy to guess.
# `punctuation_inside` leaves that word out.
VIEWS = (
    View("punctuation", "punct", PUNCT_LABELS[1:], lambda example, i: True),
    View("punctuation_inside", "punct", PUNCT_LABELS[1:], lambda ex, i: i < len(ex.words) - 1),
    View("casing", "case", CASE_LABELS, lambda example, i: i not in example.case_masked),
)


def check_predictions(examples: Sequence[Example], predictions: Predictions) -> None:
    if len(examples) != len(predictions):
        raise ValueError(f"{len(predictions)} predictions for {len(examples)} examples")
    for example, labels in zip(examples, predictions, strict=True):
        if len(example.words) != len(labels):
            raise ValueError(f"{example.id}: {len(labels)} labels for {len(example.words)} words")


def group_confusions(
    examples: Sequence[Example], predictions: Predictions, view: View
) -> np.ndarray:
    """One confusion matrix (rows gold, columns predicted) per video, in first-seen order."""
    check_predictions(examples, predictions)
    groups = {group: i for i, group in enumerate(dict.fromkeys(e.group for e in examples))}
    index = {label: i for i, label in enumerate(view.labels)}
    counts = np.zeros((len(groups), len(index), len(index)), dtype=np.int64)
    for example, labels in zip(examples, predictions, strict=True):
        matrix = counts[groups[example.group]]
        for i, (gold, predicted) in enumerate(zip(example.labels, labels, strict=True)):
            if view.keep(example, i):
                matrix[index[getattr(gold, view.field)], index[getattr(predicted, view.field)]] += 1
    return counts


def class_f1(confusion: np.ndarray) -> np.ndarray:
    """F1 per class over the last two axes; a class nobody used or predicted scores 0."""
    hits = np.diagonal(confusion, axis1=-2, axis2=-1)
    total = confusion.sum(-1) + confusion.sum(-2)
    return np.divide(2 * hits, total, out=np.zeros(hits.shape), where=total > 0)


def macro_f1(confusion: np.ndarray, view: View) -> np.ndarray:
    return class_f1(confusion)[..., [view.labels.index(name) for name in view.classes]].mean(-1)


def resample(counts: np.ndarray, resamples: int, seed: int) -> np.ndarray:
    """Summed confusion matrices of `resamples` random draws of videos."""
    draws = np.random.default_rng(seed).multinomial(
        len(counts), np.full(len(counts), 1 / len(counts)), size=resamples
    )
    return np.tensordot(draws, counts, axes=1)


def _interval(values: np.ndarray) -> list[float]:
    return [float(value) for value in np.quantile(values, [0.025, 0.975])]


def score(
    examples: Sequence[Example],
    predictions: Predictions,
    *,
    resamples: int = 1000,
    seed: int = 2026,
) -> dict[str, dict]:
    """Macro F1, its 95% interval and the F1 of each class, for every view."""
    report = {}
    for view in VIEWS:
        counts = group_confusions(examples, predictions, view)
        total = counts.sum(0)
        report[view.name] = {
            "macro_f1": float(macro_f1(total, view)),
            "interval": _interval(macro_f1(resample(counts, resamples, seed), view)),
            "class_f1": dict(zip(view.labels, class_f1(total).tolist(), strict=True)),
            "words": int(total.sum()),
        }
    return report


def compare(
    examples: Sequence[Example],
    first: Predictions,
    second: Predictions,
    *,
    resamples: int = 1000,
    seed: int = 2026,
) -> dict[str, dict]:
    """Macro F1 of `second` minus `first`, with a paired 95% interval, for every view."""
    report = {}
    for view in VIEWS:
        a, b = (group_confusions(examples, p, view) for p in (first, second))
        difference = macro_f1(resample(b, resamples, seed), view) - macro_f1(
            resample(a, resamples, seed), view
        )
        report[view.name] = {
            "difference": float(macro_f1(b.sum(0), view) - macro_f1(a.sum(0), view)),
            "interval": _interval(difference),
        }
    return report
