---
language: en
license: cc-by-4.0
library_name: onnx
base_model: google/electra-small-discriminator
datasets: [PleIAs/YouTube-Commons]
tags: [punctuation, truecasing, speech-recognition, token-classification]
---

# RECAP small 0.1

RECAP small adds commas, full stops, question marks and capitals to English speech transcripts. It is a 15 MB
ONNX file that runs on a CPU.

```text
in:   um so i was like you know what let's just go and see what happens
out:  Um, so I was like, you know what? Let's just go and see what happens.
```

## Use

```bash
pip install recap-punct
recap-punct restore "um so i was like you know what let's just go and see what happens"
```

The [recap-punct](https://github.com/Rxd3/recap-punct) package downloads the model, splits long text and writes
the labels back into it.

## Accuracy

On passages from the SponSpeech test set, macro F1 is 68.68 for punctuation and 86.58 for casing.
Edge-Punct-Casing, a 7.5 MB model for the same task, scores 60.18 and 81.06. On long text, Edge-Punct-Casing is
about 1.5 times as fast. All scores and their limits are in
[docs/results.md](https://github.com/Rxd3/recap-punct/blob/main/docs/results.md).

## Training

- **Base:** ELECTRA-small (Apache 2.0, licence text in `ELECTRA-LICENSE.txt`) with one output for punctuation and one for casing.
- **Data:** 5.4 million words from 2,790 YouTube videos in YouTube-Commons, all marked Creative Commons
  Attribution. Only transcripts with careful punctuation and casing were kept, about 2% of the English words.
- **Settings:** 4 epochs with the defaults of `recap-punct train`, then 8-bit weights.
- **Credits:** `sources.jsonl` lists every video with its channel and link.

## Limits

- English only. It does not add exclamation marks, colons, semicolons or dashes.
- Commas are its weakest mark. It can end a sentence too early, and the next word then gets a wrong capital.
- Many training videos are lectures or scripted, so casual speech may work less well.
- It has not been tested on speech-recognition output with wrong words.
- In a check of 30 training samples, 6 had faults, such as speaker names left in the text.
- It can change the meaning of a sentence by placing a mark wrongly. Check the text before legal, medical or
  other sensitive use.

## Files

SHA-256 of `model.onnx`: `efe4699b094f41c7df08712a4f58026d9439012796a9abf850d4402a5136c858`
