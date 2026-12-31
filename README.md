# RECAP

**Restore punctuation and casing in English speech transcripts, on an ordinary CPU.**

```text
in:   um so i was like you know what let's just go and see what happens
out:  Um, so I was like, you know what, let's just go and see what happens.
```

## How good is it?

| Model | Size | Punctuation F1 | Casing F1 |
| --- | ---: | ---: | ---: |
| Edge-Punct-Casing | 7.5 MB | 60.18 | 81.06 |
| RECAP small 0.1 | 15.0 MB | 68.68 | 86.58 |
| **RECAP small 0.2** | 15.0 MB | **72.10** | **87.77** |

These are scores on 4,228 passages of informal speech from videos the model never saw. Edge-Punct-Casing is
smaller and about 1.4 times as fast on long text. RECAP small was also tested on podcasts, casual interviews and the output of
three speech recognisers, with lower scores where words were misheard. [All results and their limits](https://github.com/Rxd3/recap-punct/blob/main/docs/results.md).

## What it does

- Adds commas, full stops and question marks, and corrects the casing of words.
- Leaves everything else alone: line breaks, brackets, quotes, numbers and symbols stay as they were.
- Takes text of any length. Long text is split into overlapping windows.
- Runs with ONNX Runtime. PyTorch is needed only for training.

It handles English only. It does not add exclamation marks, colons, semicolons or dashes, but it keeps
those already in the text.

## Install

```bash
pip install recap-punct
```

Python 3.10 or newer. The model (15 MB) is downloaded from this repository's release page on first use.

## Use

```python
from recap_punct import Restorer

restore = Restorer()
print(restore("hey are you coming tonight or not"))  # Hey, are you coming tonight or not?
```

```bash
recap-punct restore "hey are you coming tonight or not"
recap-punct restore --file transcript.txt > restored.txt
```

To use another model, pass its folder: `Restorer("models/mine")` or `--model models/mine`. The
`RECAP_PUNCT_MODEL` environment variable sets it for good, and `RECAP_PUNCT_CACHE` moves the download folder.

## Train, export and compare

[docs/training.md](https://github.com/Rxd3/recap-punct/blob/main/docs/training.md) has the full commands and explains the data format.

```bash
pip install "recap-punct[train,bench]"
recap-punct train --train train.jsonl --validation validation.jsonl --out runs/small
recap-punct export runs/small --out models/recap-small --name "RECAP small" --data-license "CC BY 4.0"
recap-punct benchmark --data test.jsonl --system edge=models/edge --system recap=models/recap-small
```

The benchmark reports F1 scores with 95% intervals, model size and CPU speed. It scores single
utterances and longer passages, and counts sentence-final words separately because they are easy to guess.

## Licence

The code is under the [MIT licence](https://github.com/Rxd3/recap-punct/blob/main/LICENSE). A model can carry limits from its training data, so every
exported model records its data licence in `config.json`. RECAP small was trained on openly licensed data; see the
[model card](https://github.com/Rxd3/recap-punct/blob/main/MODEL_CARD.md).
