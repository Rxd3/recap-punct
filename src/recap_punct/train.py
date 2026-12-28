"""Fine-tune a small pretrained encoder with one output for punctuation and one for casing."""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer
from torch import nn

from .data import Example, passages, training_mix
from .encoding import SpecialIds, join_pieces, pad, plan_windows, word_pieces
from .labels import CASE_LABELS, PUNCT_LABELS, WordLabel
from .metrics import VIEWS, group_confusions, macro_f1

IGNORED = -100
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


@dataclass(frozen=True)
class Encoded:
    """One model input, with the label ids at the first subword of each word."""

    ids: list[int]
    first: list[int]
    punct: list[int]
    case: list[int]


def encode(
    examples: Sequence[Example], tokenizer: Any, special: SpecialIds, max_length: int
) -> list[Encoded]:
    """Encode examples, splitting those that do not fit into one model input."""
    limit = max_length - 2
    encoded = []
    for example in examples:
        pieces = word_pieces(tokenizer, example.words, limit)
        for window in plan_windows([len(p) for p in pieces], limit, overlap=0):
            ids, first = join_pieces(pieces[window.start : window.end], special)
            punct, case = [IGNORED] * len(ids), [IGNORED] * len(ids)
            for position, word in zip(first, range(window.start, window.end), strict=True):
                punct[position] = PUNCT_LABELS.index(example.labels[word].punct)
                if word not in example.case_masked:
                    case[position] = CASE_LABELS.index(example.labels[word].case)
            encoded.append(Encoded(ids, first, punct, case))
    return encoded


def batches(
    items: Sequence[Encoded], size: int, special: SpecialIds, rng: random.Random
) -> Iterator[dict[str, torch.Tensor]]:
    """Shuffled batches of similar lengths."""
    order = sorted(range(len(items)), key=lambda i: len(items[i].ids) + rng.random() * 16)
    chunks = [order[at : at + size] for at in range(0, len(order), size)]
    rng.shuffle(chunks)
    for chunk in chunks:
        rows = [items[i] for i in chunk]
        yield {
            "input_ids": torch.tensor(pad([r.ids for r in rows], special.pad)),
            "attention_mask": torch.tensor(pad([[1] * len(r.ids) for r in rows], 0)),
            "punct": torch.tensor(pad([r.punct for r in rows], IGNORED)),
            "case": torch.tensor(pad([r.case for r in rows], IGNORED)),
        }


@torch.inference_mode()
def predict(
    model: Tagger, examples: Sequence[Example], tokenizer: Any, special: SpecialIds, max_length: int
) -> list[list[WordLabel]]:
    """Labels for validation. Long examples are split without overlap."""
    model.eval()
    device = next(model.parameters()).device
    predictions: list[list[WordLabel]] = []
    for example in examples:
        labels: list[WordLabel] = []
        for item in encode([example], tokenizer, special, max_length):
            ids = torch.tensor([item.ids], device=device)
            punct, case = model(ids, torch.ones_like(ids))
            punct_ids, case_ids = punct[0].argmax(-1).tolist(), case[0].argmax(-1).tolist()
            labels += [
                WordLabel(PUNCT_LABELS[punct_ids[i]], CASE_LABELS[case_ids[i]]) for i in item.first
            ]
        predictions.append(labels)
    return predictions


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


def train(
    training: Sequence[Example],
    validation: Sequence[Example],
    out: Path,
    config: TrainConfig,
    *,
    pretrained: tuple[Any, Tokenizer, SpecialIds] | None = None,
    log: Log = print,
) -> list[dict]:
    """Train, keep the epoch with the best validation punctuation F1, and return the history."""
    if not training or not validation:
        raise ValueError("training and validation examples are both needed")
    if {e.group for e in training} & {e.group for e in validation}:
        raise ValueError("a video is in both the training and the validation examples")
    if (out / "checkpoint.json").exists():
        raise FileExistsError(f"{out}: already holds a checkpoint")
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)
    encoder, tokenizer, special = pretrained or load_pretrained(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Tagger(encoder).to(device)
    # The data is drawn anew every epoch; its size changes little, so the first draw sets the plan.
    epoch_items = encode(training_mix(training, rng), tokenizer, special, config.max_length)
    total = config.epochs * math.ceil(len(epoch_items) / config.batch_size)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: _schedule(step, total, config.warmup)
    )
    loss_of = nn.CrossEntropyLoss(ignore_index=IGNORED, reduction="sum")
    held_out = {"utterances": list(validation), "passages": passages(validation)}
    history: list[dict] = []
    best = -1.0
    log(f"training on {device}: {len(training):,} utterances, about {total:,} steps")
    for epoch in range(1, config.epochs + 1):
        if epoch > 1:
            epoch_items = encode(training_mix(training, rng), tokenizer, special, config.max_length)
        model.train()
        began, loss_sum, steps = time.perf_counter(), 0.0, 0
        for batch in batches(epoch_items, config.batch_size, special, rng):
            batch = {name: tensor.to(device) for name, tensor in batch.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                punct, case = model(batch["input_ids"], batch["attention_mask"])
            loss = torch.zeros((), device=device)
            for logits, gold, weight in (
                (punct, batch["punct"], 1.0),
                (case, batch["case"], config.case_weight),
            ):
                known = (gold != IGNORED).sum().clamp(min=1)
                loss = loss + weight * loss_of(logits.float().flatten(0, 1), gold.flatten()) / known
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            loss_sum, steps = loss_sum + loss.item(), steps + 1
        row: dict[str, Any] = {
            "epoch": epoch,
            "loss": loss_sum / steps,
            "training_seconds": round(time.perf_counter() - began, 1),
        }
        for setting, items in held_out.items():
            predicted = predict(model, items, tokenizer, special, config.max_length)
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
