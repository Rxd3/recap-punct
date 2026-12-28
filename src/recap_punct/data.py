"""Read labelled utterances in the RECAP JSONL format and join them into longer passages.

One JSON object per line: `sample_id`, `tokens` (lowercase words), `punct_labels`, `case_labels` and
`metadata.group_id` (the source video). The end of a `sample_id` is '-<n>', the utterance's
place in its video.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .labels import CASE_LABELS, PUNCT_LABELS, WordLabel


class DataError(ValueError):
    """An input file is not in the expected format."""


@dataclass(frozen=True)
class Example:
    """Lowercase words with their labels. `case_masked` positions have no reliable casing label."""

    id: str
    group: str
    words: tuple[str, ...]
    labels: tuple[WordLabel, ...]
    case_masked: frozenset[int] = field(default_factory=frozenset)


def read_ids(path: Path) -> list[str]:
    ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(set(ids)) != len(ids):
        raise DataError(f"{path.name}: an ID is listed twice")
    return ids


def _read_masks(path: Path) -> dict[str, frozenset[int]]:
    with path.open(encoding="utf-8") as lines:
        rows = (json.loads(line) for line in lines if line.strip())
        return {row["sample_id"]: frozenset(row["excluded_positions"]) for row in rows}


def _parse(line: str, masks: dict[str, frozenset[int]], where: str) -> Example:
    try:
        row = json.loads(line)
        words, punct, case = row["tokens"], row["punct_labels"], row["case_labels"]
        sample_id, group = row["sample_id"], row["metadata"]["group_id"]
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise DataError(f"{where}: not a RECAP record ({exc!r})") from exc
    if not words or not len(words) == len(punct) == len(case):
        raise DataError(f"{where}: words and labels differ in number")
    if not set(punct) <= set(PUNCT_LABELS) or not set(case) <= set(CASE_LABELS):
        raise DataError(f"{where}: unknown label")
    labels = tuple(WordLabel(p, c) for p, c in zip(punct, case, strict=True))
    return Example(sample_id, group, tuple(words), labels, masks.get(sample_id, frozenset()))


def read_examples(path: Path, ids: Path | None = None, masks: Path | None = None) -> list[Example]:
    """The examples of a JSONL file; with `ids`, only the listed ones, which must all exist."""
    wanted = set(read_ids(ids)) if ids else None
    mask_of = _read_masks(masks) if masks else {}
    examples = []
    with path.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            if line.strip():
                example = _parse(line, mask_of, f"{path.name} line {number}")
                if wanted is None or example.id in wanted:
                    examples.append(example)
    if wanted is not None and len(examples) != len(wanted):
        raise DataError(f"{path.name}: has {len(examples)} of the {len(wanted)} listed IDs")
    return examples


def _place(example: Example) -> int:
    _, _, number = example.id.rpartition("-")
    if not number.isdigit():
        raise DataError(f"{example.id}: the ID does not end in the utterance number")
    return int(number)


def consecutive_runs(examples: Iterable[Example]) -> list[list[Example]]:
    """Utterances that directly follow each other in one video, in spoken order."""
    by_group: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        by_group[example.group].append(example)
    runs: list[list[Example]] = []
    for group in by_group.values():
        previous = None
        for example in sorted(group, key=_place):
            if previous is None or _place(example) != previous + 1:
                runs.append([])
            runs[-1].append(example)
            previous = _place(example)
    return runs


def join(examples: Sequence[Example]) -> Example:
    """One passage from several examples."""
    words: list[str] = []
    labels: list[WordLabel] = []
    masked: set[int] = set()
    for example in examples:
        masked.update(len(words) + position for position in example.case_masked)
        words.extend(example.words)
        labels.extend(example.labels)
    name = f"{examples[0].id}+{len(examples) - 1}" if len(examples) > 1 else examples[0].id
    return Example(name, examples[0].group, tuple(words), tuple(labels), frozenset(masked))


def passages(examples: Iterable[Example], min_words: int = 150) -> list[Example]:
    """Join consecutive utterances until each passage has `min_words`; shorter ends are kept."""
    result = []
    for run in consecutive_runs(examples):
        pending: list[Example] = []
        for example in run:
            pending.append(example)
            if sum(len(e.words) for e in pending) >= min_words:
                result.append(join(pending))
                pending = []
        if pending:
            result.append(join(pending))
    return result


def cut(example: Example, start: int, end: int) -> Example:
    masked = frozenset(p - start for p in example.case_masked if start <= p < end)
    return Example(
        f"{example.id}[{start}:{end}]",
        example.group,
        example.words[start:end],
        example.labels[start:end],
        masked,
    )


def training_mix(
    examples: Sequence[Example], rng: random.Random, *, max_words: int = 180, whole: float = 0.3
) -> list[Example]:
    """One epoch: some whole utterances, the rest random stretches of running speech.

    Real transcripts start and stop anywhere. A model that only sees whole utterances learns that
    the last word always ends a sentence.
    """
    mix: list[Example] = []
    for run in consecutive_runs(examples):
        if rng.random() < whole:
            mix.extend(run)
            continue
        text = join(run)
        start = 0
        while start < len(text.words):
            end = min(len(text.words), start + rng.randint(max(1, max_words // 6), max_words))
            mix.append(cut(text, start, end))
            start = end
    rng.shuffle(mix)
    return mix
