"""Made-up examples; no dataset text is stored in this repository."""

from __future__ import annotations

import json
from pathlib import Path

from recap_punct.data import Example
from recap_punct.labels import WordLabel

LOW, CAP = "LOWER", "FIRST_UPPER"


def example(video: str, number: int, words: str, marks: dict[int, str] | None = None) -> Example:
    """Words labelled as a sentence: capital first, full stop last, plus the marks given."""
    split = words.split()
    marks = {len(split) - 1: "PERIOD", **(marks or {})}
    labels = tuple(WordLabel(marks.get(i, "O"), CAP if i == 0 else LOW) for i in range(len(split)))
    return Example(f"demo:train:{video}-{number}", video, tuple(split), labels)


def write_jsonl(path: Path, examples: list[Example]) -> Path:
    rows = [
        {
            "sample_id": e.id,
            "tokens": e.words,
            "punct_labels": [label.punct for label in e.labels],
            "case_labels": [label.case for label in e.labels],
            "metadata": {"group_id": e.group},
        }
        for e in examples
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path
