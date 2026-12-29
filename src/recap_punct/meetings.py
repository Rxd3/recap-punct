"""Training text from the AMI and ICSI meeting corpora, both CC BY 4.0.

People talk freely in these meetings, and the transcripts were punctuated by hand. AMI also holds
the output of a speech recogniser for the same meetings, which gives text with real errors.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

from .asr import error_rate, heard_words, pieces, transfer, write_examples
from .data import Example, join
from .prepare import label

_NITE = "{http://nite.sourceforge.net/}"
_RANGE = re.compile(r"id\(([^)]+)\)(?:\.\.id\(([^)]+)\))?")
_CUT_OFF = re.compile(r"(?<!\S)[\w']*-(?=[\s.,?!]|$)")  # 'wan-', and a dash between words
_LOOSE_MARK = re.compile(r"\s+(?=[.,?!])")
_LETTERS = re.compile(r"(?<=[A-Z])_")
_FINAL = (".", "?", "!")


@dataclass(frozen=True)
class Turn:
    start: float
    end: float
    text: str


def tidy(text: str) -> str:
    """Remove cut-off words and dashes, and join letters spelled as 'O_G_I' or 'TV_'."""
    text = _LETTERS.sub("", _CUT_OFF.sub(" ", text))
    return " ".join(_LOOSE_MARK.sub("", " ".join(text.split())).split()).lstrip(".,?! ")


def read_ami(folder: Path) -> dict[str, dict[str, list[Turn]]]:
    """Segments of each speaker of each meeting, from the manual AMI annotations."""
    result: dict[str, dict[str, list[Turn]]] = {}
    for path in sorted((folder / "segments").glob("*.segments.xml")):
        meeting, speaker = path.name.split(".")[:2]
        words = ElementTree.parse(folder / "words" / f"{meeting}.{speaker}.words.xml").getroot()
        order = {node.get(f"{_NITE}id"): i for i, node in enumerate(words)}
        nodes = list(words)
        turns = []
        for segment in ElementTree.parse(path).getroot().iter("segment"):
            text = ""
            for child in segment.iter(f"{_NITE}child"):
                match = _RANGE.search(child.get("href", ""))
                if match is None or match.group(1) not in order:
                    continue
                first = order[match.group(1)]
                last = order.get(match.group(2), first)
                for node in nodes[first : last + 1]:
                    if node.tag == "w" and node.get("trunc") != "true":
                        text += ("" if node.get("punc") == "true" else " ") + (node.text or "")
            start, end = segment.get("transcriber_start"), segment.get("transcriber_end")
            turns.append(Turn(float(start or 0), float(end or 0), tidy(text)))
        result.setdefault(meeting, {})[speaker] = turns
    return result


def read_icsi(folder: Path) -> dict[str, dict[str, list[Turn]]]:
    """Segments of each speaker of each meeting, from the original ICSI transcripts."""
    result: dict[str, dict[str, list[Turn]]] = {}
    for path in sorted(folder.rglob("*.mrt")):
        speakers = result.setdefault(path.stem, {})
        for segment in ElementTree.parse(path).getroot().iter("Segment"):
            speaker = segment.get("Participant")
            if speaker is None or segment.get("DigitTask") == "true":
                continue
            text = " ".join(segment.itertext())
            turn = Turn(
                float(segment.get("StartTime", 0)), float(segment.get("EndTime", 0)), tidy(text)
            )
            speakers.setdefault(speaker, []).append(turn)
    return result


def sentences(turns: Iterable[Turn]) -> list[Turn]:
    """Join the segments of one speaker until one ends a sentence."""
    result: list[Turn] = []
    waiting: Turn | None = None
    for turn in turns:
        if not any(char.isalnum() for char in turn.text):
            continue
        if waiting is not None:
            turn = Turn(waiting.start, turn.end, f"{waiting.text} {turn.text}")
        waiting = None if turn.text.endswith(_FINAL) else turn
        if waiting is None:
            result.append(turn)
    return result


def conversation(speakers: dict[str, list[Turn]]) -> str:
    """All speakers in the order they started. Short remarks during another turn are left out."""
    turns = sorted(
        (t for one in speakers.values() for t in sentences(one)), key=lambda turn: turn.start
    )
    texts, busy_until = [], 0.0
    for turn in turns:
        if len(turn.text.split()) <= 2 and turn.end <= busy_until:
            continue
        texts.append(turn.text)
        busy_until = max(busy_until, turn.end)
    return " ".join(texts)


def read_ami_heard(folder: Path, meeting: str, speaker: str) -> list[str]:
    """What the recogniser heard on one speaker's microphone."""
    found = sorted(folder.rglob(f"{meeting}.{speaker}.words.xml"))
    if not found:
        return []
    nodes = ElementTree.parse(found[0]).getroot().iter("w")
    return heard_words(" ".join(node.text or "" for node in nodes))


def held_out(meeting: str, share: float = 0.08) -> bool:
    """Whether a meeting is for validation. Meetings of one group stay together."""
    group = meeting[:-1] if meeting[-1].isalpha() else meeting[:3]
    digest = hashlib.sha256(group.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") < share * 2**64


def build_meetings(
    out: Path,
    *,
    ami: Path | None = None,
    ami_heard: Path | None = None,
    icsi: Path | None = None,
    max_error_rate: float = 0.35,
) -> dict[str, float]:
    """Write train.jsonl, validation.jsonl and heard-validation.jsonl, with their masks."""
    out.mkdir(parents=True)
    done: dict[str, list[Example]] = {"train": [], "validation": [], "heard-validation": []}
    counts: Counter[str] = Counter()
    errors: Counter[str] = Counter()
    sources = {"ami": read_ami(ami) if ami else {}, "icsi": read_icsi(icsi) if icsi else {}}
    for source, meetings in sources.items():
        for meeting, speakers in meetings.items():
            split = "validation" if held_out(meeting) else "train"
            whole = label(f"{source}:{meeting}", meeting, conversation(speakers))
            done[split] += pieces(whole) if whole.words else []
            counts[f"{source} {split} words"] += len(whole.words)
            for speaker, turns in speakers.items() if source == "ami" and ami_heard else ():
                assert ami_heard is not None
                name = f"ami-heard:{meeting}.{speaker}"
                heard = read_ami_heard(ami_heard, meeting, speaker)
                said = [label(name, meeting, turn.text) for turn in sentences(turns)]
                if not heard or not said:
                    continue
                example, found = transfer(join(said), heard, name)
                if error_rate(found) > max_error_rate:
                    counts["heard: too many errors"] += 1
                    continue
                errors += found
                done["heard-validation" if split == "validation" else split] += pieces(example)
                counts[f"heard {split} words"] += len(example.words)
    for split, examples in done.items():
        write_examples(out / f"{split}.jsonl", examples)
    return {**counts, "heard word error rate": round(error_rate(errors), 3)}
