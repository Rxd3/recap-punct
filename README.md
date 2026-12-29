# RECAP

**Restore punctuation and casing in English speech transcripts, on an ordinary CPU.**

```text
in:   um so i was like you know what let's just go and see what happens
out:  Um, so I was like, you know what? Let's just go and see what happens.
```

> **Status: the first model is trained and tested, but not published yet.** Until then, you need to train your own.

## How good is it?

| Model | Size | Punctuation F1 | Casing F1 |
| --- | ---: | ---: | ---: |
| Edge-Punct-Casing | 7.5 MB | 60.18 | 81.06 |
| **RECAP small** | 15.0 MB | **68.68** | **86.58** |

These are scores on 4,228 passages of informal speech from videos the model never saw. Edge-Punct-Casing is
smaller and about 1.5 times as fast on long text. [All results and their limits](docs/results.md).

## What it does

- Adds commas, full stops and question marks, and corrects the casing of words.
- Leaves everything else alone: line breaks, brackets, quotes, numbers and symbols stay as they were.
- Takes text of any length. Long text is split into overlapping windows.
- Runs with ONNX Runtime. PyTorch is needed only for training.

It handles English only. It does not add exclamation marks, colons, semicolons or dashes, but it keeps
those already in the text.

## Install

```bash
git clone https://github.com/Rxd3/recap-punct
cd recap-punct
pip install .
```

Python 3.10 or newer.

## Use

```python
from recap_punct import Restorer

restore = Restorer("models/recap-small")
print(restore("hello everyone how are you"))
```

```bash
recap-punct restore "hello everyone how are you" --model models/recap-small
recap-punct restore --file transcript.txt --model models/recap-small > restored.txt
```

Set `RECAP_PUNCT_MODEL` to the model folder to leave out `--model`.

## Train, export and compare

[docs/training.md](docs/training.md) has the full commands and explains the data format.

```bash
pip install ".[train,bench]"
recap-punct train --train train.jsonl --validation validation.jsonl --out runs/small
recap-punct export runs/small --out models/recap-small --name "RECAP small" --data-license "CC BY 4.0"
recap-punct benchmark --data test.jsonl --system edge=models/edge --system recap=models/recap-small
```

The benchmark reports F1 scores with 95% intervals, model size and CPU speed. It scores single
utterances and longer passages, and counts sentence-final words separately because they are easy to guess.

## Licence

The code is under the [MIT licence](LICENSE). A model can carry limits from its training data, so every
exported model records its data licence in `config.json`. RECAP small was trained on openly licensed data; see the
[model card](MODEL_CARD.md).

RECAP began as a university project by the RECAP team. Its label rules and evaluation design come from the
[original repository](https://github.com/Rxd3/RECAP).
