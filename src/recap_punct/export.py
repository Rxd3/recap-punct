"""Turn a training checkpoint into the ONNX model folder that `Restorer` reads."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import torch

from .labels import CASE_LABELS, PUNCT_LABELS
from .train import load_checkpoint


def export(
    checkpoint: Path, out: Path, *, name: str, data_license: str, quantize: bool = True
) -> Path:
    """Write model.onnx (8-bit unless `quantize` is False), tokenizer.json and config.json to `out`.

    `data_license` is the licence of the training data. It is stored with the model, because it can
    limit how the model may be used.
    """
    if (out / "model.onnx").exists():
        raise FileExistsError(f"{out}: already holds a model")
    model, details = load_checkpoint(checkpoint)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        full = Path(scratch) / "model.onnx"
        ids = torch.ones((2, 8), dtype=torch.long)
        batch, length = torch.export.Dim("batch"), torch.export.Dim("length")
        torch.onnx.export(
            model,
            (ids, torch.ones_like(ids)),
            str(full),
            input_names=["input_ids", "attention_mask"],
            output_names=["punct_logits", "case_logits"],
            dynamic_shapes={
                "input_ids": {0: batch, 1: length},
                "attention_mask": {0: batch, 1: length},
            },
            dynamo=True,
            external_data=False,
        )
        if quantize:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            quantize_dynamic(full, out / "model.onnx", weight_type=QuantType.QInt8)
        else:
            shutil.copyfile(full, out / "model.onnx")
    shutil.copyfile(checkpoint / "tokenizer.json", out / "tokenizer.json")
    config = {
        "name": name,
        "data_license": data_license,
        "quantized": quantize,
        "max_length": details["train_config"]["max_length"],
        "special_ids": details["special_ids"],
        "punct_labels": PUNCT_LABELS,
        "case_labels": CASE_LABELS,
        "pretrained": details["train_config"]["pretrained"],
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return out
