"""Words that sound alike, to imitate the mistakes of a speech recogniser."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

_STRESS = re.compile(r"\d")
_GAP = "_"


def read_pronunciations(path: Path) -> dict[str, tuple[str, ...]]:
    """The first pronunciation of each word in a CMUdict file, without stress."""
    result: dict[str, tuple[str, ...]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        word, *phones = line.partition("#")[0].split()
        if "(" not in word:
            result[word] = tuple(_STRESS.sub("", phone) for phone in phones)
    return result


def _patterns(phones: tuple[str, ...]) -> list[tuple[str, ...]]:
    """Keys that two pronunciations share if one sound at most is changed, added or left out."""
    changed = [(*phones[:i], _GAP, *phones[i + 1 :]) for i in range(len(phones))]
    added = [(*phones[:i], _GAP, *phones[i:]) for i in range(len(phones) + 1)]
    return changed + added


def similar_words(
    vocab: Sequence[str],
    counts: np.ndarray,
    pronunciations: dict[str, tuple[str, ...]],
    *,
    choices: int = 8,
    min_count: int = 20,
    seed: int = 2026,
) -> np.ndarray:
    """For each word, `choices` words that differ in one sound at most; -1 fills empty rows.

    Common words are drawn more often, because recognisers prefer them. `counts` says how often
    each word of `vocab` occurs.
    """
    rng = np.random.default_rng(seed)
    known = [i for i, word in enumerate(vocab) if word in pronunciations]
    by_pattern: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i in known:
        if counts[i] >= min_count:
            for pattern in set(_patterns(pronunciations[vocab[i]])):
                by_pattern[pattern].append(i)
    table = np.full((len(vocab), choices), -1, dtype=np.int32)
    for i in known:
        patterns = _patterns(pronunciations[vocab[i]])
        near = sorted({j for p in patterns for j in by_pattern.get(p, ())} - {i})
        if near:
            weights = np.sqrt(counts[near])
            table[i] = rng.choice(near, size=choices, p=weights / weights.sum())
    return table
