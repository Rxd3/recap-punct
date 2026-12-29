"""Build training data from transcripts that already have punctuation and casing.

Most public transcripts are raw captions without punctuation. A transcript is kept only if its marks
and capitals look like careful writing; the rest would teach the model to leave marks out.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from .corpus import Corpus
from .data import Example
from .labels import WordLabel, case_of
from .text import has_inner_capital, split_words

_TAG = re.compile(r"\[[^\[\]]{0,80}\]|<[^<>]{0,80}>")
_SOUND = re.compile(
    r"\((?:[^()]*\b)?(?:music|laugh\w*|applause|cheer\w*|chuckl\w*|sighs?|inaudible|silence)\b[^()]*\)",
    re.IGNORECASE,
)
_TIMECODE = re.compile(r"\b\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?\b")
_TURN = re.compile(r">>+|♪+|♫+")
_SPEAKER = re.compile(r"(?:(?<=^)|(?<=[.?!] ))(?:[A-Z][A-Z.'-]+ ?){1,3}:(?= )")
_NAME = re.compile(r"(?:(?<=^)|(?<=[.?!] ))([A-Z][\w.'-]*(?: [A-Z][\w.'-]*){0,2}):(?= )")
_NOT_NAMES = frozenset(
    "Note Example Step Tip Question Answer Rule Fact Part Chapter Number".split()
)
_NAME_REPEATS = 3
_GLUED = re.compile(r"(?<=[a-z][.?!,])(?=[A-Z][a-z])")
_DASH = re.compile(r"--|[–—]|\s-(?=\s|$)")
_ELLIPSIS = re.compile(r"\.{2,}|…")

LICENSE = "creative commons attribution"


@dataclass(frozen=True)
class Transcript:
    video: str
    channel: str
    text: str
    title: str = ""
    link: str = ""
    license: str = ""


@dataclass(frozen=True)
class Limits:
    min_words: int = 100
    channel_words: int = 60_000
    utterance_words: int = 15
    validation_share: float = 0.03
    caption_words: int = 6_000  # per video


def _without_repeated_names(text: str) -> str:
    """Remove labels such as 'John Smith:' that recur at sentence starts of one transcript."""
    seen = Counter(match.group(1) for match in _NAME.finditer(text))
    names = {n for n, times in seen.items() if times >= _NAME_REPEATS and n not in _NOT_NAMES}
    return _NAME.sub(lambda match: "" if match.group(1) in names else match.group(), text)


def clean(text: str) -> str:
    """Remove what was not spoken: tags, sound notes, timecodes, speaker names and web codes."""
    text = html.unescape(html.unescape(text)).replace("\u00a0", " ").replace("’", "'")
    text = " ".join(text.split())
    for pattern in (_TAG, _SOUND, _TIMECODE, _TURN):
        text = " ".join(pattern.sub(" ", text).split())
    text = _GLUED.sub(" ", " ".join(_SPEAKER.sub("", text).split()))
    return " ".join(_without_repeated_names(text).split())


def _mark(gap: str, last: bool) -> str:
    """The label for the characters between two words, with the label rules of the RECAP data."""
    if not last:
        gap = _ELLIPSIS.sub(" ", gap)
    if "?" in gap:
        return "QUESTION"
    if any(mark in gap for mark in ".!;…"):
        return "PERIOD"
    return "COMMA" if any(mark in gap for mark in ",:") or _DASH.search(gap) else "O"


def label(name: str, group: str, text: str) -> Example:
    """Lowercase words and their labels, read from written text."""
    words = split_words(text)
    labels, masked = [], set()
    for i, word in enumerate(words):
        last = i == len(words) - 1
        until = len(text) if last else words[i + 1].start
        following = "" if last else words[i + 1].before
        mark = _mark(word.after + text[word.end : until] + following, last)
        if last and mark == "O" and word.surface.endswith("."):  # '... in the U.S.'
            mark = "PERIOD"
        labels.append(WordLabel(mark, case_of(word.surface)))
        if has_inner_capital(word.surface):
            masked.add(i)
    return Example(
        name, group, tuple(w.model_input for w in words), tuple(labels), frozenset(masked)
    )


def problem(example: Example, limits: Limits) -> str | None:
    """Why a labelled transcript is not careful writing, or None if it is good enough."""
    total = len(example.words)
    if total < limits.min_words:
        return "short"
    marks = Counter(item.punct for item in example.labels)
    ends = marks["PERIOD"] + marks["QUESTION"]
    if not 3 <= 100 * ends / total <= 20:
        return "sentence ends"
    if not 2 <= 100 * marks["COMMA"] / total <= 15:
        return "commas"
    capitals = sum(item.case != "LOWER" for item in example.labels)
    if not 5 <= 100 * capitals / total <= 30:
        return "capitals"
    if 100 * sum(item.case == "ALL_UPPER" for item in example.labels) / total > 5:
        return "capitals"
    if any(w == "i" and item.case == "LOWER" for w, item in _pairs(example)):
        return "lowercase i"
    longest = run = starts = small_starts = 0
    previous = "PERIOD"
    for word, item in _pairs(example):
        if previous in ("PERIOD", "QUESTION") and word[0].isalpha():
            starts += 1
            small_starts += item.case == "LOWER"
        run = 0 if item.punct in ("PERIOD", "QUESTION") else run + 1
        longest = max(longest, run)
        previous = item.punct
    if small_starts > 0.1 * starts:
        return "lowercase sentence starts"
    return "very long sentence" if longest > 120 else None


def _pairs(example: Example) -> Iterator[tuple[str, WordLabel]]:
    return zip(example.words, example.labels, strict=True)


def utterances(example: Example, min_words: int) -> list[Example]:
    """Cut a transcript after sentence ends, into pieces of at least `min_words`.

    The remainder after the last sentence end is left out, because it was cut off.
    """
    pieces: list[Example] = []
    start = 0
    for i, item in enumerate(example.labels):
        if item.punct in ("PERIOD", "QUESTION") and i + 1 - start >= min_words:
            pieces.append(
                Example(
                    f"{example.id}-{len(pieces)}",
                    example.group,
                    example.words[start : i + 1],
                    example.labels[start : i + 1],
                    frozenset(p - start for p in example.case_masked if start <= p <= i),
                )
            )
            start = i + 1
    return pieces


def is_caption(example: Example, limits: Limits) -> bool:
    """Whether a transcript looks like raw recogniser output: long, with next to no marks."""
    marked = sum(item.punct != "O" for item in example.labels)
    return len(example.words) >= 3 * limits.min_words and marked <= 0.01 * len(example.words)


def _is_validation(channel: str, share: float) -> bool:
    """Whole channels go to validation, so no speaker or show is on both sides."""
    digest = hashlib.sha256(channel.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") < share * 2**64


def read_youtube_commons(path: Path) -> Iterator[Transcript]:
    """English originals of one YouTube-Commons Parquet file."""
    import pyarrow.parquet as parquet

    columns = ["video_id", "channel_id", "channel", "text", "title", "license"]
    languages = ["original_language", "transcription_language"]
    for batch in parquet.ParquetFile(path).iter_batches(256, columns=columns + languages):
        for row in batch.to_pylist():
            if all(str(row[name]).lower() in ("en", "english") for name in languages):
                yield Transcript(
                    row["video_id"],
                    row["channel_id"] or row["channel"] or row["video_id"],
                    row["text"] or "",
                    row["title"] or "",
                    f"https://www.youtube.com/watch?v={row['video_id']}",
                    row["license"] or "",
                )


def _credit(item: Transcript, split: str, words: int) -> dict:
    return {
        "video": item.video,
        "link": item.link,
        "title": item.title,
        "channel": item.channel,
        "license": item.license,
        "split": split,
        "words": words,
    }


def prepare(
    transcripts: Iterable[Transcript],
    out: Path,
    *,
    source: str,
    excluded: frozenset[str] = frozenset(),
    limits: Limits | None = None,
    captions: int = 0,
) -> dict[str, int]:
    """Write train.jsonl, validation.jsonl and their masks to the new folder `out`.

    With `captions`, captions.npz gets up to that many words of raw captions without marks, for a
    teacher model to label. They come from channels outside the validation data.

    sources.jsonl credits every video used, which CC BY asks for. The result counts what was kept
    and why the rest was dropped.
    """
    limits = limits or Limits()
    out.mkdir(parents=True)
    seen_videos: set[str] = set()
    seen_texts: set[bytes] = set()
    channel_words: Counter[str] = Counter()
    caption_channels: Counter[str] = Counter()
    caption_texts: list[list[str]] = []
    counts: Counter[str] = Counter()
    names: tuple[str, ...] = ("train", "validation", "train.masks", "validation.masks", "sources")
    names += ("captions.sources",) if captions else ()
    files = {name: (out / f"{name}.jsonl").open("w", encoding="utf-8") for name in names}

    def write(name: str, row: dict) -> None:
        files[name].write(json.dumps(row, ensure_ascii=False) + "\n")

    def reason_to_drop(item: Transcript, example: Example) -> str | None:
        if item.video in excluded:
            return "excluded video"
        if not item.license.lower().startswith(LICENSE):
            return "licence"
        digest = hashlib.sha256(" ".join(example.words).encode("utf-8")).digest()
        if item.video in seen_videos or digest in seen_texts:
            return "duplicate"
        reason = problem(example, limits)
        if reason is None and channel_words[item.channel] >= limits.channel_words:
            return "channel limit"
        if reason is None:
            seen_videos.add(item.video)
            seen_texts.add(digest)
        return reason

    try:
        for item in transcripts:
            split = (
                "validation" if _is_validation(item.channel, limits.validation_share) else "train"
            )
            example = label(f"{source}:{split}:{item.video}", item.video, clean(item.text))
            reason = reason_to_drop(item, example)
            if reason:
                counts[f"dropped: {reason}"] += 1
                usable = reason not in ("excluded video", "licence", "duplicate", "channel limit")
                if (
                    usable
                    and split == "train"
                    and counts["caption words"] < captions
                    and caption_channels[item.channel] < limits.channel_words
                    and is_caption(example, limits)
                ):
                    words = [sys.intern(w) for w in example.words[: limits.caption_words]]
                    seen_videos.add(item.video)
                    caption_texts.append(words)
                    caption_channels[item.channel] += len(words)
                    counts["caption words"] += len(words)
                    counts["caption transcripts"] += 1
                    write("captions.sources", _credit(item, "captions", len(words)))
                continue
            used = 0
            for piece in utterances(example, limits.utterance_words):
                if channel_words[item.channel] >= limits.channel_words:
                    break
                write(
                    split,
                    {
                        "sample_id": piece.id,
                        "tokens": piece.words,
                        "punct_labels": [one.punct for one in piece.labels],
                        "case_labels": [one.case for one in piece.labels],
                        "metadata": {"group_id": piece.group},
                    },
                )
                if piece.case_masked:
                    masked = sorted(piece.case_masked)
                    write(f"{split}.masks", {"sample_id": piece.id, "excluded_positions": masked})
                used += len(piece.words)
                channel_words[item.channel] += len(piece.words)
            counts[f"{split} transcripts"] += 1
            counts[f"{split} words"] += used
            write("sources", _credit(item, split, used))
    finally:
        for file in files.values():
            file.close()
    if caption_texts:
        Corpus.from_texts(caption_texts).save(out / "captions.npz")
    counts["channels"] = len(channel_words)
    result = dict(sorted(counts.items()))
    (out / "counts.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
