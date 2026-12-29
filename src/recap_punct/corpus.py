"""Labelled running text in arrays, so that tens of millions of words fit in memory.

Every word has a target distribution over the punctuation labels and one over the casing labels, in
steps of 1/255. A careful transcript gives certain targets, a teacher model gives uncertain ones. A
target of zeros is unknown and is not trained on.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .data import Example, consecutive_runs, join
from .encoding import SpecialIds, plan_windows, word_pieces
from .labels import CASE_LABELS, PUNCT_LABELS, WordLabel

P = len(PUNCT_LABELS)
C = len(CASE_LABELS)
SURE = 255
_CHUNK = 1_000_000
_LOWER, _FIRST = P + CASE_LABELS.index("LOWER"), P + CASE_LABELS.index("FIRST_UPPER")
_SENTENCE_ENDS = [PUNCT_LABELS.index("PERIOD"), PUNCT_LABELS.index("QUESTION")]


@dataclass(frozen=True)
class Corpus:
    """Texts joined end to end. Text number i is words[starts[i] : starts[i + 1]]."""

    vocab: list[str]
    words: np.ndarray  # int32, positions in `vocab`
    targets: np.ndarray  # uint8, one row per word: punctuation, then casing
    ends: np.ndarray  # bool, the last word of an utterance
    starts: np.ndarray  # int64

    def __len__(self) -> int:
        return len(self.words)

    def save(self, path: Path) -> None:
        vocab = np.frombuffer("\n".join(self.vocab).encode("utf-8"), dtype=np.uint8)
        with path.open("wb") as file:
            np.savez(
                file,
                vocab=vocab,
                words=self.words,
                targets=self.targets,
                ends=self.ends,
                starts=self.starts,
            )

    @classmethod
    def load(cls, path: Path) -> Corpus:
        with np.load(path) as data:
            vocab = data["vocab"].tobytes().decode("utf-8").split("\n")
            return cls(vocab, data["words"], data["targets"], data["ends"], data["starts"])

    @classmethod
    def from_texts(cls, texts: Iterable[Sequence[str]]) -> Corpus:
        """Unlabelled words, one sequence per text."""
        index: dict[str, int] = {}
        parts, starts = [], [0]
        for words in texts:
            ids = [index.setdefault(word, len(index)) for word in words]
            parts.append(np.array(ids, dtype=np.int32))
            starts.append(starts[-1] + len(words))
        joined = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int32)
        total = len(joined)
        targets = np.zeros((total, P + C), dtype=np.uint8)
        return cls(list(index), joined, targets, np.zeros(total, dtype=bool), np.array(starts))

    @classmethod
    def from_examples(cls, examples: Sequence[Example], *, joined: bool = True) -> Corpus:
        """Labelled examples. With `joined`, utterances that follow each other become one text."""
        runs = consecutive_runs(examples) if joined else [[example] for example in examples]
        texts = [join(run) for run in runs]
        corpus = cls.from_texts(text.words for text in texts)
        at = 0
        for run, text in zip(runs, texts, strict=True):
            for i, item in enumerate(text.labels):
                corpus.targets[at + i, PUNCT_LABELS.index(item.punct)] = SURE
                if i not in text.case_masked:
                    corpus.targets[at + i, P + CASE_LABELS.index(item.case)] = SURE
            for example in run:
                at += len(example.words)
                corpus.ends[at - 1] = True
        return corpus


def merge(corpora: Sequence[Corpus]) -> Corpus:
    index: dict[str, int] = {}
    words, starts, offset = [], [np.zeros(1, dtype=np.int64)], 0
    for one in corpora:
        renumber = np.array([index.setdefault(w, len(index)) for w in one.vocab], dtype=np.int32)
        words.append(renumber[one.words])
        starts.append(one.starts[1:] + offset)
        offset += len(one)
    return Corpus(
        list(index),
        np.concatenate(words),
        np.concatenate([one.targets for one in corpora]),
        np.concatenate([one.ends for one in corpora]),
        np.concatenate(starts),
    )


def labels_of(probabilities: np.ndarray) -> list[WordLabel]:
    """The most likely labels of each row of [punctuation, casing] scores."""
    punct = probabilities[:, :P].argmax(1).tolist()
    case = probabilities[:, P:].argmax(1).tolist()
    return [WordLabel(PUNCT_LABELS[p], CASE_LABELS[c]) for p, c in zip(punct, case, strict=True)]


def with_teacher(corpus: Corpus, probabilities: np.ndarray, trust: float = 1.0) -> Corpus:
    """Targets mixed with a teacher's probabilities; unknown targets become the teacher's.

    `trust` is the teacher's share where a target is known. Texts without utterance ends get them
    at the teacher's sentence ends.
    """
    targets = np.empty_like(corpus.targets)
    for at in range(0, len(corpus), _CHUNK):  # in parts, because floats need four times the memory
        rows = slice(at, at + _CHUNK)
        old, new = corpus.targets[rows], probabilities[rows].astype(np.float32)
        mixed = trust * new + (1 - trust) * old.astype(np.float32) / SURE
        for part in (slice(0, P), slice(P, P + C)):
            unknown = old[:, part].max(1) == 0
            mixed[unknown, part] = new[unknown, part]
        targets[rows] = np.rint(mixed * SURE).astype(np.uint8)
    ends = corpus.ends
    if not ends.any():
        ends = np.isin(probabilities[:, :P].argmax(1), _SENTENCE_ENDS)
        ends[corpus.starts[1:] - 1] = True
    return replace(corpus, targets=targets, ends=ends)


def select(corpus: Corpus, keep: np.ndarray) -> Corpus:
    """Only the texts whose entry in the boolean array `keep` is true."""
    sizes = np.diff(corpus.starts)
    rows = np.repeat(keep, sizes)
    starts = np.concatenate([[0], np.cumsum(sizes[keep])])
    return Corpus(corpus.vocab, corpus.words[rows], corpus.targets[rows], corpus.ends[rows], starts)


@dataclass(frozen=True)
class Noise:
    """How to imitate a speech recogniser. Rates are drawn anew for every text."""

    clean_texts: float = 0.4  # share of texts without errors
    max_rate: float = 0.25  # errors per word in the worst texts
    replaced: float = 0.6  # of the errors; the rest after `deleted` are inserted words
    deleted: float = 0.25


_FILLERS = ("uh", "um", "a", "the", "and", "i")


def add_errors(
    corpus: Corpus, similar: np.ndarray, rng: np.random.Generator, noise: Noise | None = None
) -> Corpus:
    """A copy with recogniser-like errors. `similar[w]` lists words that sound like w, or -1.

    Labels move as in `asr.transfer`: the mark of a deleted word goes to the word before it, and
    casing is unknown where a word is wrong.
    """
    noise = noise or Noise()
    vocab, extra = _with_words(corpus.vocab, _FILLERS)
    total, texts = len(corpus), len(corpus.starts) - 1
    rates = rng.random(texts) * noise.max_rate * (rng.random(texts) >= noise.clean_texts)
    chance = np.repeat(rates, np.diff(corpus.starts))
    wrong = rng.random(total) < chance
    kind = rng.random(total)
    words, targets, ends = corpus.words.copy(), corpus.targets.copy(), corpus.ends.copy()

    at = np.flatnonzero(wrong & (kind < noise.replaced))
    new = similar[words[at], rng.integers(0, similar.shape[1], len(at))]
    at, new = at[new >= 0], new[new >= 0]
    words[at] = new
    targets[at, P:] = 0

    gone = wrong & (kind >= noise.replaced) & (kind < noise.replaced + noise.deleted)
    first = np.zeros(total, dtype=bool)
    first[corpus.starts[:-1]] = True
    gone &= ~first  # a text never becomes empty, and a mark always has a word before it
    mark = targets[:, :P].argmax(1)
    for i in np.flatnonzero(gone & ((mark > 0) | ends)).tolist():
        before = i - 1
        while gone[before]:
            before -= 1
        if mark[i] > mark[before]:
            mark[before] = mark[i]
            targets[before, :P] = targets[i, :P]
        ends[before] |= ends[i]

    more = wrong & (kind >= noise.replaced + noise.deleted)
    copies = np.where(gone, 0, np.where(more, 2, 1))
    source = np.repeat(np.arange(total), copies)
    position = np.cumsum(copies) - copies  # of the first copy of each word
    added = position[more]
    words, targets, ends = words[source], targets[source], ends[source]
    repeated = rng.random(len(added)) < 0.5  # speakers and recognisers both repeat words
    filler = np.array(extra, dtype=np.int32)[rng.integers(0, len(extra), len(added))]
    words[added] = np.where(repeated, words[added], filler)
    targets[added] = 0
    targets[added, 0] = SURE
    ends[added] = False
    sizes = np.add.reduceat(copies, corpus.starts[:-1]) if texts else np.zeros(0, dtype=np.int64)
    result = Corpus(vocab, words, targets, ends, np.concatenate([[0], np.cumsum(sizes)]))
    _capitalise(result)
    return result


def _with_words(vocab: list[str], words: Sequence[str]) -> tuple[list[str], list[int]]:
    index = {word: i for i, word in enumerate(vocab)}
    places = [index.setdefault(word, len(index)) for word in words]
    return list(index), places


def _capitalise(corpus: Corpus) -> None:
    """A lowercase word that now follows a sentence end starts the sentence."""
    starts = np.zeros(len(corpus), dtype=bool)
    starts[1:] = np.isin(corpus.targets[:-1, :P].argmax(1), _SENTENCE_ENDS)
    starts[corpus.starts[:-1]] = False
    small = starts & (corpus.targets[:, _LOWER] == SURE)
    corpus.targets[small, _LOWER] = 0
    corpus.targets[small, _FIRST] = SURE


class Pieces:
    """The subwords of a corpus, joined end to end."""

    def __init__(self, corpus: Corpus, tokenizer: object, limit: int) -> None:
        table = word_pieces(tokenizer, corpus.vocab, limit)
        sizes = np.array([len(p) for p in table], dtype=np.int64)
        flat = np.array([i for p in table for i in p], dtype=np.int32)
        begin = np.cumsum(sizes) - sizes
        per_word = sizes[corpus.words]
        self.offsets = np.concatenate([[0], np.cumsum(per_word)])
        parts = [np.zeros(0, dtype=np.int32)]
        for at in range(0, len(corpus), _CHUNK):
            size = per_word[at : at + _CHUNK]
            local = np.cumsum(size) - size
            shift = np.repeat(begin[corpus.words[at : at + _CHUNK]] - local, size)
            parts.append(flat[shift + np.arange(len(shift))])
        self.ids = np.concatenate(parts)
        self.limit = limit

    def fit(self, spans: np.ndarray) -> np.ndarray:
        """Split (start, end) word spans that have more subwords than `limit`."""
        result = []
        for start, end in spans.tolist():
            while self.offsets[end] - self.offsets[start] > self.limit:
                last = self.offsets[start] + self.limit
                cut = int(np.searchsorted(self.offsets, last, side="right")) - 1
                result.append((start, cut))
                start = cut
            result.append((start, end))
        return np.array(result, dtype=np.int64).reshape(-1, 2)

    def batch(self, spans: np.ndarray, special: SpecialIds) -> tuple[np.ndarray, np.ndarray]:
        """(input ids, attention mask) of some spans, padded."""
        sizes = self.offsets[spans[:, 1]] - self.offsets[spans[:, 0]]
        ids = np.full((len(spans), int(sizes.max()) + 2), special.pad, dtype=np.int64)
        mask = np.zeros_like(ids)
        ids[:, 0] = special.cls
        for row, (start, size) in enumerate(zip(spans[:, 0], sizes, strict=True)):
            begin = self.offsets[start]
            ids[row, 1 : size + 1] = self.ids[begin : begin + size]
            ids[row, size + 1] = special.sep
            mask[row, : size + 2] = 1
        return ids, mask

    def first(self, start: int, end: int) -> np.ndarray:
        """Where the first subword of each word stands in the model input of one span."""
        return self.offsets[start:end] - self.offsets[start] + 1


def random_spans(
    corpus: Corpus, rng: np.random.Generator, *, max_words: int = 180, whole: float = 0.3
) -> np.ndarray:
    """One epoch of (start, end) spans: some whole utterances, the rest random stretches.

    Real transcripts start and stop anywhere. A model that only sees whole utterances learns that
    the last word always ends a sentence.
    """
    spans = []
    last = np.flatnonzero(corpus.ends) + 1
    for start, end in zip(corpus.starts[:-1].tolist(), corpus.starts[1:].tolist(), strict=True):
        if rng.random() < whole:
            lo, hi = np.searchsorted(last, [start + 1, end + 1])
            cuts = [start, *last[lo:hi].tolist()]
            if cuts[-1] < end:
                cuts.append(end)
            spans += list(zip(cuts, cuts[1:], strict=False))
            continue
        while start < end:
            stop = min(end, start + int(rng.integers(max(1, max_words // 6), max_words + 1)))
            spans.append((start, stop))
            start = stop
    return np.array(spans, dtype=np.int64).reshape(-1, 2)


def similar_lengths(
    sizes: np.ndarray, batch_size: int, rng: np.random.Generator
) -> Iterator[np.ndarray]:
    """Row numbers in shuffled batches of similar sizes."""
    order = np.argsort(sizes + rng.random(len(sizes)) * 16)
    starts = np.arange(0, len(order), batch_size)
    rng.shuffle(starts)
    for at in starts.tolist():
        yield order[at : at + batch_size]


def reading_windows(corpus: Corpus, pieces: Pieces, overlap: int) -> tuple[np.ndarray, np.ndarray]:
    """Windows over every text as (start, end) spans, and the part of each whose labels count."""
    spans, kept = [], []
    sizes = np.diff(pieces.offsets)
    for start, end in zip(corpus.starts[:-1].tolist(), corpus.starts[1:].tolist(), strict=True):
        for w in plan_windows(sizes[start:end].tolist(), pieces.limit, overlap):
            spans.append((start + w.start, start + w.end))
            kept.append((start + w.keep_start, start + w.keep_end))
    shape = (-1, 2)
    return np.array(spans, dtype=np.int64).reshape(shape), np.array(kept, dtype=np.int64).reshape(
        shape
    )
