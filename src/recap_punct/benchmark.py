"""Score punctuation tools on the same words, alone and against each other."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

from .data import Example, passages
from .labels import MARKS, WordLabel, case_of
from .metrics import VIEWS, Predictions, compare, score

_LABEL_OF = {mark: label for label, mark in MARKS.items() if mark}


class System(Protocol):
    name: str
    size_bytes: int

    def predict(self, texts: Sequence[Sequence[str]]) -> list[list[WordLabel]]: ...


def labels_from_text(words: Sequence[str], restored: str) -> list[WordLabel]:
    """Read word labels from the text a tool returned for `words`. The tool must keep the words."""
    chunks = restored.split()
    if len(chunks) != len(words):
        raise ValueError(f"the tool returned {len(chunks)} words for {len(words)}")
    labels = []
    for word, chunk in zip(words, chunks, strict=True):
        surface, rest = chunk[: len(word)], chunk[len(word) :]
        if surface.lower() != word.lower():
            raise ValueError(f"the tool changed the word {word!r} to {chunk!r}")
        labels.append(WordLabel(_LABEL_OF.get(rest[:1], "O"), case_of(surface)))
    return labels


class RecapSystem:
    """A RECAP model folder."""

    def __init__(self, folder: Path, threads: int = 1) -> None:
        from .restorer import Restorer

        self._restorer = Restorer(folder, threads=threads)
        self.name = self._restorer.name
        self.size_bytes = (folder / "model.onnx").stat().st_size

    def predict(self, texts: Sequence[Sequence[str]]) -> list[list[WordLabel]]:
        # One text at a time, like the other tools, so the speeds can be compared.
        return [self._restorer.label_words([words])[0] for words in texts]


class EdgePunctCasing:
    """Edge-Punct-Casing (Jian You, Apache-2.0) through sherpa-onnx."""

    def __init__(self, folder: Path, threads: int = 1) -> None:
        import sherpa_onnx

        model = folder / "model.int8.onnx"
        for path in (model, folder / "bpe.vocab"):
            if not path.is_file():
                raise FileNotFoundError(f"{path}: not found")
        self.name = "Edge-Punct-Casing (int8)"
        self.size_bytes = model.stat().st_size
        self._tool = sherpa_onnx.OnlinePunctuation(
            sherpa_onnx.OnlinePunctuationConfig(
                model_config=sherpa_onnx.OnlinePunctuationModelConfig(
                    cnn_bilstm=str(model), bpe_vocab=str(folder / "bpe.vocab"), num_threads=threads
                )
            )
        )

    def predict(self, texts: Sequence[Sequence[str]]) -> list[list[WordLabel]]:
        return [
            labels_from_text(words, self._tool.add_punctuation_with_case(" ".join(words)))
            for words in texts
        ]


SYSTEMS: dict[str, Callable[[Path], System]] = {"recap": RecapSystem, "edge": EdgePunctCasing}


def open_system(spec: str) -> System:
    """A system from '<kind>=<folder>', for example 'edge=models/edge'."""
    kind, _, folder = spec.partition("=")
    if kind not in SYSTEMS or not folder:
        raise ValueError(f"{spec!r}: expected <kind>=<folder> with kind {' or '.join(SYSTEMS)}")
    return SYSTEMS[kind](Path(folder))


def run(
    examples: Sequence[Example], systems: Sequence[System], *, resamples: int = 1000
) -> dict[str, object]:
    """Score every system on single utterances and on passages of joined utterances."""
    if not examples:
        raise ValueError("there are no examples to score")
    report: dict[str, object] = {
        "systems": [{"name": s.name, "size_bytes": s.size_bytes} for s in systems]
    }
    for setting, items in (("utterances", list(examples)), ("passages", passages(examples))):
        words = [example.words for example in items]
        total = sum(len(w) for w in words)
        scores, predictions = [], []
        for system in systems:
            system.predict(words[:20])  # warm up, so loading costs are not timed
            began = time.perf_counter()
            predicted: Predictions = system.predict(words)
            seconds = time.perf_counter() - began
            predictions.append(predicted)
            scores.append(
                {
                    **score(items, predicted, resamples=resamples),
                    "words_per_second": total / seconds,
                }
            )
        report[setting] = {
            "examples": len(items),
            "words": total,
            "scores": scores,
            "versus_first": [
                compare(items, predictions[0], other, resamples=resamples)
                for other in predictions[1:]
            ],
        }
    return report


def _range(interval: Sequence[float]) -> str:
    low, high = (100 * value for value in interval)
    return f"{low:.2f}–{high:.2f}"


def to_markdown(report: dict) -> str:
    """The report as Markdown tables."""
    systems = report["systems"]
    lines = []
    for setting in ("utterances", "passages"):
        part = report[setting]
        lines += [f"### {setting.capitalize()} ({part['examples']:,}, {part['words']:,} words)", ""]
        lines.append(
            "| System | Size | "
            + " | ".join(v.name.replace("_", " ") for v in VIEWS)
            + " | Words/s |"
        )
        lines.append("| --- |" + " ---: |" * (len(VIEWS) + 2))
        for system, scores in zip(systems, part["scores"], strict=True):
            cells = [
                f"{100 * scores[v.name]['macro_f1']:.2f} ({_range(scores[v.name]['interval'])})"
                for v in VIEWS
            ]
            lines.append(
                f"| {system['name']} | {system['size_bytes'] / 1e6:.1f} MB | "
                + " | ".join(cells)
                + f" | {scores['words_per_second']:,.0f} |"
            )
        lines.append("")
        for system, difference in zip(systems[1:], part["versus_first"], strict=True):
            row = difference["punctuation"]
            low, high = (100 * value for value in row["interval"])
            lines.append(
                f"{system['name']} minus {systems[0]['name']}, punctuation: "
                f"{100 * row['difference']:+.2f} points (95% interval {low:+.2f} to {high:+.2f})."
            )
            lines.append("")
    return "\n".join(lines)
