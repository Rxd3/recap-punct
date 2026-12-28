"""The label vocabulary: the mark after each word, and the casing of the word."""

from __future__ import annotations

from typing import NamedTuple

PUNCT_LABELS = ("O", "COMMA", "PERIOD", "QUESTION")
CASE_LABELS = ("LOWER", "FIRST_UPPER", "ALL_UPPER")
MARKS = {"O": "", "COMMA": ",", "PERIOD": ".", "QUESTION": "?"}


class WordLabel(NamedTuple):
    punct: str
    case: str


def case_of(word: str) -> str:
    """Casing label of a written word. A single capital such as 'I' counts as FIRST_UPPER."""
    letters = [char for char in word if char.isalpha()]
    if not letters or not letters[0].isupper():
        return "LOWER"
    if len(letters) > 1 and all(char.isupper() for char in letters):
        return "ALL_UPPER"
    return "FIRST_UPPER"


def apply_case(word: str, case: str) -> str:
    """Write a lowercase word with the given casing label."""
    if case == "ALL_UPPER":
        return word.upper()
    if case == "FIRST_UPPER":
        for i, char in enumerate(word):
            if char.isalpha():
                return word[:i] + char.upper() + word[i + 1 :]
    return word
