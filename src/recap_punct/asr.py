"""Label the output of a speech recogniser with the marks and casing of a careful transcript.

A recogniser drops, adds and confuses words, so its words are first aligned with the transcript.
Each mark then moves to the word that was heard in its place.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from .data import Example
from .labels import PUNCT_LABELS, WordLabel, capitalise_sentences
from .prepare import label
from .text import split_words

_ANGLE_TAG = re.compile(r"<[^<>]*>")
_ENDS = ("PERIOD", "QUESTION")
_ERROR = 10_000  # large, so that the preference between equal paths never adds an error


def align(reference: Sequence[str], heard: Sequence[str]) -> list[tuple[int | None, int | None]]:
    """Pairs (reference position, heard position) of a shortest edit path, in order.

    None stands for a word that the other side does not have. Among equally short paths, words with
    the same first letter are paired first, because misheard words often share it.
    """
    n, m = len(reference), len(heard)
    index = {word: i for i, word in enumerate(dict.fromkeys([*reference, *heard]))}
    a = np.array([index[w] for w in reference], dtype=np.int32)
    b = np.array([index[w] for w in heard], dtype=np.int32)
    first_a = np.array([ord(w[0]) for w in reference], dtype=np.int32)
    first_b = np.array([ord(w[0]) for w in heard], dtype=np.int32)
    steps = np.arange(m + 1, dtype=np.int32) * _ERROR
    # The move that reaches each cell: 0 pairs two words, 1 skips a reference word, 2 a heard one.
    moves = np.full((n + 1, m + 1), 2, dtype=np.int8)
    moves[1:, 0] = 1
    row = steps.copy()
    for i in range(1, n + 1):
        paired = np.full(m + 1, (n + m + 1) * _ERROR, dtype=np.int32)
        paired[1:] = row[:-1] + (b != a[i - 1]) * (_ERROR + (first_b != first_a[i - 1]))
        skipped = row + _ERROR
        best = np.minimum(paired, skipped)
        row = np.minimum.accumulate(best - steps) + steps
        moves[i][row == skipped] = 1
        moves[i][row == paired] = 0
    path: list[tuple[int | None, int | None]] = []
    i, j = n, m
    while i or j:
        move = int(moves[i, j])
        i, j = i - (move != 2), j - (move != 1)
        path.append((None if move == 2 else i, None if move == 1 else j))
    return path[::-1]


def transfer(reference: Example, heard: Sequence[str], name: str) -> tuple[Example, Counter[str]]:
    """The heard words with the labels of the reference, and the counts of each kind of error.

    - A mark after a word that was not heard moves to the heard word before it.
    - A mark after a word heard as several words goes after the last of them.
    - Casing is masked where another word was heard, because its right casing is unknown.
    """
    marks = ["O"] * len(heard)
    cases = ["LOWER"] * len(heard)
    masked: set[int] = set()
    counts: Counter[str] = Counter(reference=len(reference.words))
    last_heard: int | None = None
    replaced = False  # the last reference word was heard as another word
    for ref, hyp in align(reference.words, heard):
        if ref is None:
            assert hyp is not None
            counts["inserted"] += 1
            masked.add(hyp)
            if replaced and last_heard is not None:
                marks[hyp], marks[last_heard] = marks[last_heard], "O"
            last_heard = hyp
            continue
        gold = reference.labels[ref]
        if hyp is None:
            counts["deleted"] += 1
            if last_heard is not None and _rank(gold.punct) > _rank(marks[last_heard]):
                marks[last_heard] = gold.punct
            continue
        replaced = reference.words[ref] != heard[hyp]
        marks[hyp], cases[hyp], last_heard = gold.punct, gold.case, hyp
        if replaced:
            counts["replaced"] += 1
        if replaced or ref in reference.case_masked:
            masked.add(hyp)
    # If the first word of a sentence was not heard, the next one starts the sentence.
    labels = capitalise_sentences(WordLabel(m, c) for m, c in zip(marks, cases, strict=True))
    example = Example(name, reference.group, tuple(heard), tuple(labels), frozenset(masked))
    return example, counts


def _rank(mark: str) -> int:
    return PUNCT_LABELS.index(mark)


def error_rate(counts: Counter[str]) -> float:
    """Word error rate: replaced, deleted and inserted words per reference word."""
    errors = counts["replaced"] + counts["deleted"] + counts["inserted"]
    return errors / max(1, counts["reference"])


def read_rev(path: Path) -> str:
    """The text of a transcript in the .nlp table format of Rev's speech-datasets."""
    lines = path.read_text(encoding="utf-8").splitlines()
    names = lines[0].split("|")
    word, mark = names.index("token"), names.index("punctuation")
    rows = [line.split("|") for line in lines[1:] if line]
    return " ".join(row[word] + row[mark] for row in rows if not _ANGLE_TAG.search(row[word]))


def heard_words(text: str) -> list[str]:
    """The lowercase words of recogniser output, without any marks it already has."""
    return [word.surface.lower().rstrip(".") for word in split_words(text)]


def pieces(example: Example, min_words: int = 15) -> list[Example]:
    """Cut after sentence ends into pieces of at least `min_words`; the rest is the last piece."""
    cuts = [0]
    for i, item in enumerate(example.labels, 1):
        if item.punct in _ENDS and i - cuts[-1] >= min_words:
            cuts.append(i)
    if cuts[-1] < len(example.words):
        cuts.append(len(example.words))
    return [
        Example(
            f"{example.id}-{n}",
            example.group,
            example.words[start:end],
            example.labels[start:end],
            frozenset(p - start for p in example.case_masked if start <= p < end),
        )
        for n, (start, end) in enumerate(zip(cuts, cuts[1:], strict=False))
    ]


def in_test(recording: str, share: float = 0.67) -> bool:
    """Whether a recording belongs to the test part. The others are for development."""
    digest = hashlib.sha256(recording.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") < share * 2**64


def write_examples(path: Path, examples: Iterable[Example]) -> None:
    """Write the RECAP JSONL format, and the masks next to it."""
    masks = path.with_suffix(".masks.jsonl")
    with path.open("w", encoding="utf-8") as rows, masks.open("w", encoding="utf-8") as hidden:
        for one in examples:
            row = {
                "sample_id": one.id,
                "tokens": one.words,
                "punct_labels": [item.punct for item in one.labels],
                "case_labels": [item.case for item in one.labels],
                "metadata": {"group_id": one.group},
            }
            rows.write(json.dumps(row, ensure_ascii=False) + "\n")
            if one.case_masked:
                mask = {"sample_id": one.id, "excluded_positions": sorted(one.case_masked)}
                hidden.write(json.dumps(mask) + "\n")


def build_test(
    references: Path, heard: dict[str, Path], out: Path, *, source: str
) -> dict[str, dict]:
    """Write development and test files for the reference words and for each recogniser.

    `references` and the folders in `heard` hold one .nlp file per recording, with equal names.
    """
    out.mkdir(parents=True, exist_ok=True)
    texts = {path.stem: read_rev(path) for path in sorted(references.glob("*.nlp"))}
    if not texts:
        raise ValueError(f"{references}: has no .nlp files")
    gold = {name: label(f"{source}:{name}", name, text) for name, text in texts.items()}
    report: dict[str, dict] = {}
    for system, folder in {"reference": None, **heard}.items():
        counts: Counter[str] = Counter()
        done: dict[str, list[Example]] = {"dev": [], "test": []}
        for name, reference in gold.items():
            example = reference
            if folder is not None:
                words = heard_words(read_rev(folder / f"{name}.nlp"))
                example, found = transfer(reference, words, f"{source}-{system}:{name}")
                counts += found
            done["test" if in_test(name) else "dev"] += pieces(example)
        for split, examples in done.items():
            write_examples(out / f"{system}.{split}.jsonl", examples)
        report[system] = {
            "word_error_rate": round(error_rate(counts), 4) if folder else 0.0,
            "words": {s: sum(len(e.words) for e in examples) for s, examples in done.items()},
            "recordings": {s: len({e.group for e in examples}) for s, examples in done.items()},
        }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
