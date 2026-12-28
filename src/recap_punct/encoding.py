"""Turn words into model inputs. Training and inference share this code, so they stay equal."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SpecialIds:
    cls: int
    sep: int
    pad: int


@dataclass(frozen=True)
class Window:
    """Words [start, end) of a text; the predictions for [keep_start, keep_end) are used."""

    start: int
    end: int
    keep_start: int
    keep_end: int


def word_pieces(tokenizer: Any, words: Sequence[str], limit: int) -> list[list[int]]:
    """Subword ids of each word, cut to `limit`. A word is never empty: it gets the unknown id."""
    if not words:
        return []
    unknown = tokenizer.token_to_id("[UNK]")
    encoded = tokenizer.encode_batch(list(words), add_special_tokens=False)
    return [(item.ids or [unknown])[:limit] for item in encoded]


def plan_windows(lengths: Sequence[int], max_pieces: int, overlap: int) -> list[Window]:
    """Cover all words with windows of at most `max_pieces` subwords.

    Neighbouring windows share up to `overlap` words, and each takes half of the shared part, so
    no prediction is made at the edge of a window unless it is the edge of the text.
    """
    if any(length > max_pieces for length in lengths):
        raise ValueError("a word is longer than a window")
    spans: list[tuple[int, int]] = []
    start, total = 0, len(lengths)
    while start < total:
        end, used = start, 0
        while end < total and used + lengths[end] <= max_pieces:
            used += lengths[end]
            end += 1
        spans.append((start, end))
        if end == total:
            break
        start = max(start + 1, end - min(overlap, (end - start) // 2))
    cuts = [0] + [(b[0] + a[1]) // 2 for a, b in zip(spans, spans[1:], strict=False)] + [total]
    return [Window(s, e, cuts[i], cuts[i + 1]) for i, (s, e) in enumerate(spans)]


def join_pieces(
    pieces: Sequence[Sequence[int]], special: SpecialIds
) -> tuple[list[int], list[int]]:
    """(input ids with special tokens, position of each word's first subword)."""
    ids, first = [special.cls], []
    for piece in pieces:
        first.append(len(ids))
        ids.extend(piece)
    ids.append(special.sep)
    return ids, first


def pad(rows: Sequence[Sequence[int]], value: int) -> list[list[int]]:
    width = max(len(row) for row in rows)
    return [list(row) + [value] * (width - len(row)) for row in rows]
