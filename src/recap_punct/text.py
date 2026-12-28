"""Split text into words the model can label, and write the labels back into the same text.

Whitespace, brackets, quotes and symbols are kept exactly as they were. Only the casing of words
and the marks , . ? after them are rewritten.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .labels import MARKS, WordLabel, apply_case

_CHUNK = re.compile(r"\S+")
_EDGES = re.compile(r"^([^\w$£€#@]*)(.*?)([^\w%]*)$", re.DOTALL)
_REWRITTEN = re.compile(r"[,.?]+")
_KEPT_MARKS = re.compile(r"[!:;…]")
_INITIALISM = re.compile(r"(?:[a-z]\.)+[a-z]")
_ABBREVIATIONS = frozenset(
    "mr mrs ms dr prof st jr sr rev sgt capt lt vs etc cf approx inc ltd vol ph.d".split()
)


@dataclass(frozen=True)
class Word:
    """One word of the input: text[start:end], with what surrounds it inside that chunk."""

    start: int
    end: int
    before: str
    surface: str
    after: str

    @property
    def model_input(self) -> str:
        return self.surface.lower()


def split_words(text: str) -> list[Word]:
    """The words of `text`. Chunks without a letter or digit, such as '-', are not words."""
    words = []
    for chunk in _CHUNK.finditer(text):
        match = _EDGES.match(chunk.group())
        if match is None or not any(char.isalnum() for char in match.group(2)):
            continue
        before, surface, after = match.groups()
        low = surface.lower()
        if after.startswith(".") and (low in _ABBREVIATIONS or _INITIALISM.fullmatch(low)):
            surface, after = surface + ".", after[1:]
        words.append(Word(chunk.start(), chunk.end(), before, surface, after))
    return words


def _has_inner_capital(surface: str) -> bool:
    """True for deliberate mixed casing such as 'iPhone' or 'McDonald'."""
    letters = [char for char in surface if char.isalpha()]
    return any(c.isupper() for c in letters[1:]) and any(c.islower() for c in letters)


def _with_mark(after: str, mark: str) -> str:
    """Put the predicted mark where the old one stood, or after closing brackets and quotes."""
    if _KEPT_MARKS.search(after):  # the model does not know these marks, so it must not erase them
        return after
    old = _REWRITTEN.search(after)
    rest = _REWRITTEN.sub("", after)
    position = old.start() if old else len(rest)
    return rest[:position] + mark + rest[position:]


def write_labels(text: str, words: Sequence[Word], labels: Sequence[WordLabel]) -> str:
    """`text` with one label applied to each word."""
    if len(words) != len(labels):
        raise ValueError(f"{len(labels)} labels for {len(words)} words")
    parts = []
    position = 0
    for word, label in zip(words, labels, strict=True):
        surface = word.surface
        if not _has_inner_capital(surface):
            surface = apply_case(surface.lower(), label.case)
        mark = MARKS[label.punct]
        if mark == "." and surface.endswith("."):  # 'etc.' already ends the sentence
            mark = ""
        parts += [text[position : word.start], word.before, surface, _with_mark(word.after, mark)]
        position = word.end
    parts.append(text[position:])
    return "".join(parts)
