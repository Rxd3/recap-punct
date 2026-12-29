"""Fine-tune a small pretrained encoder with one output for punctuation and one for casing."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tokenizers import Tokenizer
from torch import nn

from .corpus import (
    SURE,
    C,
    Corpus,
    P,
    Pieces,
    add_errors,
    labels_of,
    merge,
    random_spans,
    reading_windows,
    similar_lengths,
    with_teacher,
)
from .data import Example, passages
from .encoding import SpecialIds
from .labels import CASE_LABELS, PUNCT_LABELS
from .metrics import VIEWS, group_confusions, macro_f1
from .sounds import read_pronunciations, similar_words

Log = Callable[[str], None]


@dataclass(frozen=True)
class TrainConfig:
    pretrained: str = "google/electra-small-discriminator"
    revision: str = "main"
    max_length: int = 256
    epochs: int = 4
    batch_size: int = 32
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup: float = 0.05
    case_weight: float = 0.5
    seed: int = 2026
    errors: bool = False  # imitate a speech recogniser's mistakes in the labelled text
    gold_repeats: int = 1  # passes over the labelled text for each pass over the teacher's


class Tagger(nn.Module):
    """An encoder with a punctuation head and a casing head on every subword."""

    def __init__(self, encoder: Any) -> None:
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(0.1)
        self.punct = nn.Linear(encoder.config.hidden_size, len(PUNCT_LABELS))
        self.case = nn.Linear(encoder.config.hidden_size, len(CASE_LABELS))

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask)[0]
        hidden = self.dropout(hidden)
        return self.punct(hidden), self.case(hidden)


@torch.inference_mode()
def probabilities(
    model: Tagger,
    corpus: Corpus,
    tokenizer: Any,
    special: SpecialIds,
    max_length: int,
    *,
    batch_size: int = 64,
    overlap: int = 40,
    log: Log | None = None,
) -> np.ndarray:
    """One row per word: probabilities of the punctuation labels, then of the casing labels."""
    model.eval()
    device = next(model.parameters()).device
    pieces = Pieces(corpus, tokenizer, max_length - 2)
    spans, kept = reading_windows(corpus, pieces, overlap)
    result = np.zeros((len(corpus), P + C), dtype=np.float16)
    order = np.argsort(pieces.offsets[spans[:, 1]] - pieces.offsets[spans[:, 0]])
    for step, at in enumerate(range(0, len(order), batch_size)):
        rows = order[at : at + batch_size]
        ids, mask = pieces.batch(spans[rows], special)
        with _autocast(device):
            punct, case = model(_to(ids, device), _to(mask, device))
        scores = torch.cat([punct.float().softmax(-1), case.float().softmax(-1)], -1).cpu().numpy()
        for row, number in enumerate(rows.tolist()):
            start = spans[number, 0]
            keep_start, keep_end = kept[number]
            first = pieces.offsets[keep_start:keep_end] - pieces.offsets[start] + 1
            result[keep_start:keep_end] = scores[row, first]
        if log and step % 500 == 0:
            log(f"labelled {at:,} of {len(order):,} windows")
    return result


def _autocast(device: torch.device) -> torch.autocast:
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def _to(array: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(array).to(device, non_blocking=True)


def load_pretrained(config: TrainConfig) -> tuple[Any, Tokenizer, SpecialIds]:
    from transformers import AutoModel, AutoTokenizer

    encoder = AutoModel.from_pretrained(config.pretrained, revision=config.revision)
    fast = AutoTokenizer.from_pretrained(config.pretrained, revision=config.revision, use_fast=True)
    special = SpecialIds(fast.cls_token_id, fast.sep_token_id, fast.pad_token_id)
    # Windows are cut here, not by the tokenizer, so its own cutting and padding are switched off.
    settings = {**json.loads(fast.backend_tokenizer.to_str()), "truncation": None, "padding": None}
    return encoder, Tokenizer.from_str(json.dumps(settings)), special


def save_checkpoint(
    folder: Path,
    model: Tagger,
    tokenizer: Any,
    special: SpecialIds,
    config: TrainConfig,
    notes: dict,
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    model.encoder.config.save_pretrained(folder / "encoder")
    torch.save(model.state_dict(), folder / "weights.pt")
    tokenizer.save(str(folder / "tokenizer.json"))
    details = {"special_ids": asdict(special), "train_config": asdict(config), **notes}
    (folder / "checkpoint.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")


def load_checkpoint(folder: Path) -> tuple[Tagger, dict]:
    from transformers import AutoConfig, AutoModel

    encoder = AutoModel.from_config(AutoConfig.from_pretrained(folder / "encoder"))
    model = Tagger(encoder)
    model.load_state_dict(torch.load(folder / "weights.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model, json.loads((folder / "checkpoint.json").read_text(encoding="utf-8"))


def _schedule(step: int, total: int, warmup: float) -> float:
    rising = max(1, math.ceil(total * warmup))
    return min((step + 1) / rising, max(0.0, (total - step) / max(1, total - rising)))


def _loss(
    logits: tuple[torch.Tensor, torch.Tensor],
    places: tuple[torch.Tensor, torch.Tensor],
    targets: torch.Tensor,
    case_weight: float,
) -> torch.Tensor:
    """Cross-entropy with target distributions, averaged over the words with a known target."""
    loss = torch.zeros((), device=targets.device)
    parts = ((logits[0], targets[:, :P], 1.0), (logits[1], targets[:, P:], case_weight))
    for scores, wanted, weight in parts:
        logs = scores[places].float().log_softmax(-1)
        known = (wanted.sum(-1) > 0).sum().clamp(min=1)
        loss = loss - weight * (wanted * logs).sum() / known
    return loss


def _epoch(
    gold: Corpus,
    taught: Corpus | None,
    similar: np.ndarray | None,
    config: TrainConfig,
    rng: np.random.Generator,
) -> Corpus:
    """The text of one epoch, with new recogniser errors every time."""
    copies = [
        add_errors(gold, similar, rng) if similar is not None else gold
        for _ in range(config.gold_repeats if taught else 1)
    ]
    return merge([*copies, taught]) if taught else merge(copies)


def _batches(
    corpus: Corpus,
    tokenizer: Any,
    special: SpecialIds,
    config: TrainConfig,
    rng: np.random.Generator,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """(input ids, attention mask, row and column of each word, targets of each word)."""
    pieces = Pieces(corpus, tokenizer, config.max_length - 2)
    spans = pieces.fit(random_spans(corpus, rng))
    sizes = pieces.offsets[spans[:, 1]] - pieces.offsets[spans[:, 0]]
    for rows in similar_lengths(sizes, config.batch_size, rng):
        chosen = spans[rows]
        ids, mask = pieces.batch(chosen, special)
        row = np.repeat(np.arange(len(chosen)), chosen[:, 1] - chosen[:, 0])
        column = np.concatenate([pieces.first(start, end) for start, end in chosen])
        wanted = np.concatenate([corpus.targets[start:end] for start, end in chosen])
        yield ids, mask, row, column, wanted.astype(np.float32) / SURE


def train(
    training: Sequence[Example],
    validation: Sequence[Example],
    out: Path,
    config: TrainConfig,
    *,
    taught: Corpus | None = None,
    pronunciations: Path | None = None,
    teacher: Path | None = None,
    pretrained: tuple[Any, Tokenizer, SpecialIds] | None = None,
    log: Log = print,
) -> list[dict]:
    """Train, keep the epoch with the best validation punctuation F1, and return the history.

    `taught` is more text, labelled by a teacher model. `teacher` is a checkpoint whose opinion is
    mixed into the labels of `training`. `pronunciations` is a CMUdict file, used if
    `config.errors` is set.
    """
    if not training or not validation:
        raise ValueError("training and validation examples are both needed")
    if {e.group for e in training} & {e.group for e in validation}:
        raise ValueError("a video is in both the training and the validation examples")
    if (out / "checkpoint.json").exists():
        raise FileExistsError(f"{out}: already holds a checkpoint")
    if config.errors and pronunciations is None:
        raise ValueError("imitating recogniser errors needs a pronunciation file")
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    gold = Corpus.from_examples(training)
    if teacher is not None:
        gold = with_teacher(gold, teach(teacher, gold), trust=0.5)
    similar = None
    if config.errors and pronunciations is not None:
        counts = np.bincount(gold.words, minlength=len(gold.vocab))
        similar = similar_words(gold.vocab, counts, read_pronunciations(pronunciations))
    encoder, tokenizer, special = pretrained or load_pretrained(config)
    device = _device()
    model = Tagger(encoder).float().to(device)  # some checkpoints load as float16, which overflows
    held_out = {
        name: (items, Corpus.from_examples(items, joined=False))
        for name, items in (("utterances", list(validation)), ("passages", passages(validation)))
    }
    # The data is drawn anew every epoch; its size changes little, so the first draw sets the plan.
    text = _epoch(gold, taught, similar, config, rng)
    planned = len(Pieces(text, tokenizer, config.max_length - 2).fit(random_spans(text, rng)))
    total = config.epochs * math.ceil(planned / config.batch_size)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: _schedule(step, total, config.warmup)
    )
    history: list[dict] = []
    best = -1.0
    log(f"training on {device}: {len(text):,} words an epoch, about {total:,} steps")
    for epoch in range(1, config.epochs + 1):
        if epoch > 1:
            text = _epoch(gold, taught, similar, config, rng)
        model.train()
        began, steps = time.perf_counter(), 0
        loss_sum = torch.zeros((), device=device)
        for arrays in _batches(text, tokenizer, special, config, rng):
            ids, mask, row_of, column_of, wanted = (_to(one, device) for one in arrays)
            with _autocast(device):
                logits = model(ids, mask)
            loss = _loss(logits, (row_of, column_of), wanted, config.case_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            loss_sum += loss.detach()
            steps += 1
            if steps % 500 == 0:
                rate = steps / (time.perf_counter() - began)
                log(f"epoch {epoch}: step {steps:,}, {rate:.1f} steps a second")
        row: dict[str, Any] = {
            "epoch": epoch,
            "loss": loss_sum.item() / steps,
            "training_seconds": round(time.perf_counter() - began, 1),
        }
        for setting, (items, corpus) in held_out.items():
            scores = probabilities(model, corpus, tokenizer, special, config.max_length)
            labels = labels_of(scores)
            predicted = [
                labels[start:end]
                for start, end in zip(corpus.starts, corpus.starts[1:], strict=False)
            ]
            row[setting] = {
                view.name: float(macro_f1(group_confusions(items, predicted, view).sum(0), view))
                for view in VIEWS
            }
        # Both settings count: short clips and running speech are both real inputs.
        row["selection"] = sum(row[s]["punctuation"] for s in held_out) / len(held_out)
        history.append(row)
        log(json.dumps(row))
        if row["selection"] > best:
            best = row["selection"]
            save_checkpoint(out, model, tokenizer, special, config, {"best_epoch": epoch})
    (out / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    return history


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def teach(checkpoint: Path, corpus: Corpus, *, log: Log | None = None) -> np.ndarray:
    """The probabilities that a trained checkpoint gives to the labels of each word."""
    model, details = load_checkpoint(checkpoint)
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    special = SpecialIds(**details["special_ids"])
    length = details["train_config"]["max_length"]
    return probabilities(model.to(_device()), corpus, tokenizer, special, length, log=log)
