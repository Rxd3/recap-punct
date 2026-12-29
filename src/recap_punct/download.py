"""Fetch the published model once and keep it in a cache folder."""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

MODEL = "recap-small-0.1"
URL = "https://github.com/Rxd3/recap-punct/releases/download/v0.1.0"
SHA256 = {
    "model.onnx": "efe4699b094f41c7df08712a4f58026d9439012796a9abf850d4402a5136c858",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "config.json": "90549a33c2dd8db009f91c594435be2ac5a6f3dd3e513cf7f0b4153525708dd1",
}


def cache_folder() -> Path:
    """$RECAP_PUNCT_CACHE, or recap-punct in the user's cache folder."""
    chosen = os.environ.get("RECAP_PUNCT_CACHE")
    if chosen:
        return Path(chosen)
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "recap-punct"


def _fetch(name: str, target: Path) -> None:
    """Download one file. It appears under its real name only once its checksum is right."""
    try:
        with urllib.request.urlopen(f"{URL}/{name}", timeout=60) as response:
            content = response.read()
    except OSError as exc:
        raise ConnectionError(f"could not download the model from {URL}/{name}: {exc}") from exc
    if hashlib.sha256(content).hexdigest() != SHA256[name]:
        raise ConnectionError(f"{URL}/{name}: the download is damaged or is not the expected file")
    handle, partial = tempfile.mkstemp(dir=target.parent)
    with os.fdopen(handle, "wb") as file:
        file.write(content)
    os.replace(partial, target)


def published_model() -> Path:
    """The folder of the published model; missing files are downloaded first."""
    folder = cache_folder() / MODEL
    folder.mkdir(parents=True, exist_ok=True)
    for name in SHA256:
        if not (folder / name).is_file():
            _fetch(name, folder / name)
    return folder
