# Changelog

## 0.2.0

- Publish RECAP small 0.2: more accurate punctuation and casing at the same size and speed. It downloads on first use.
- Train a small model on raw captions labelled by a larger teacher model (`prepare --captions`, `teach`, `train --taught`).
- Build tests from real speech-recognition output (`asr-test`).
- Train faster, with less memory.

## 0.1.0

- Restore punctuation and casing from Python or the command line, for text of any length.
- Build openly licensed training data from YouTube-Commons, with a list of credits.
- Train a small two-output tagger, export it to 8-bit ONNX, and benchmark it against Edge-Punct-Casing.
- Publish RECAP small, the first model. It was trained on openly licensed data and downloads on first use.
