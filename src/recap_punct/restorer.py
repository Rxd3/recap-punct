"""Run a RECAP model with ONNX Runtime."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np

from .encoding import SpecialIds, Window, join_pieces, pad, plan_windows, word_pieces
from .labels import CASE_LABELS, PUNCT_LABELS, WordLabel, capitalise_sentences
from .text import split_words, write_labels

MODEL_ENV = "RECAP_PUNCT_MODEL"
MODEL_FILES = ("model.onnx", "tokenizer.json", "config.json")


class ModelNotFoundError(FileNotFoundError):
    """No model folder was given, or the folder is not a RECAP model."""


class Restorer:
    """Restores punctuation and casing with the model in `model_dir`.

    Without `model_dir`, the folder named by the RECAP_PUNCT_MODEL environment variable is used.
    """

    def __init__(
        self, model_dir: str | os.PathLike[str] | None = None, *, threads: int = 0
    ) -> None:
        import onnxruntime
        from tokenizers import Tokenizer

        chosen = model_dir or os.environ.get(MODEL_ENV)
        if not chosen:
            raise ModelNotFoundError(
                f"no model given: pass a model folder or set {MODEL_ENV}; none is published yet"
            )
        folder = Path(chosen)
        missing = [name for name in MODEL_FILES if not (folder / name).is_file()]
        if missing:
            raise ModelNotFoundError(f"{folder}: not a RECAP model, missing {', '.join(missing)}")
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if (tuple(config["punct_labels"]), tuple(config["case_labels"])) != (
            PUNCT_LABELS,
            CASE_LABELS,
        ):
            raise ValueError(f"{folder}: the model uses labels this version does not know")
        self.name = str(config["name"])
        self._max_pieces = int(config["max_length"]) - 2
        self._special = SpecialIds(**config["special_ids"])
        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = onnxruntime.InferenceSession(
            str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def __call__(self, text: str) -> str:
        return self.restore(text)

    def restore(self, text: str) -> str:
        """`text` with punctuation and casing restored. Everything else in it stays as it was."""
        words = split_words(text)
        labels = self.label_words([[word.model_input for word in words]])[0]
        return write_labels(text, words, labels)

    def label_words(
        self, texts: Sequence[Sequence[str]], *, batch_size: int = 16, overlap: int = 40
    ) -> list[list[WordLabel]]:
        """Labels for lowercase words, one list per text."""
        jobs: list[tuple[int, Window, list[int], list[int]]] = []
        for index, words in enumerate(texts):
            pieces = word_pieces(self._tokenizer, words, self._max_pieces)
            for window in plan_windows([len(p) for p in pieces], self._max_pieces, overlap):
                ids, first = join_pieces(pieces[window.start : window.end], self._special)
                jobs.append((index, window, ids, first))
        results: list[list[WordLabel | None]] = [[None] * len(words) for words in texts]
        jobs.sort(key=lambda job: len(job[2]))  # similar lengths together, so little padding
        for at in range(0, len(jobs), batch_size):
            batch = jobs[at : at + batch_size]
            punct, case = self._run([ids for _, _, ids, _ in batch])
            for row, (index, window, _, first) in enumerate(batch):
                for word in range(window.keep_start, window.keep_end):
                    position = first[word - window.start]
                    results[index][word] = WordLabel(
                        PUNCT_LABELS[punct[row, position]], CASE_LABELS[case[row, position]]
                    )
        return [
            capitalise_sentences(label for label in labels if label is not None)
            for labels in results
        ]

    def _run(self, rows: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
        ids = np.array(pad(rows, self._special.pad), dtype=np.int64)
        mask = np.array(pad([[1] * len(row) for row in rows], 0), dtype=np.int64)
        punct, case = self._session.run(
            ["punct_logits", "case_logits"], {"input_ids": ids, "attention_mask": mask}
        )
        return punct.argmax(-1), case.argmax(-1)


@lru_cache(maxsize=2)
def _cached(model_dir: str) -> Restorer:
    return Restorer(model_dir)


def restore(text: str, model_dir: str | os.PathLike[str] | None = None) -> str:
    """Restore one text. The model is loaded once and reused."""
    return _cached(os.fspath(model_dir or os.environ.get(MODEL_ENV, "")))(text)
