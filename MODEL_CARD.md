---
language: en
license: cc-by-4.0
library_name: onnx
base_model: google/electra-small-discriminator
datasets: [PleIAs/YouTube-Commons]
tags: [punctuation, truecasing, speech-recognition, token-classification]
---

# RECAP small 0.2

RECAP small adds commas, full stops, question marks and capitals to English speech transcripts. It is a 15 MB
ONNX file that runs on a CPU.

```text
in:   um so i was like you know what let's just go and see what happens
out:  Um, so I was like, you know what, let's just go and see what happens.
```

## Use

```bash
pip install recap-punct
recap-punct restore "um so i was like you know what let's just go and see what happens"
```

The [recap-punct](https://github.com/Rxd3/recap-punct) package downloads the model, splits long text and writes
the labels back into it.

## Accuracy

Macro F1 on passages of about 150 words that the model never saw:

| Test set | Punctuation, 0.1 | Punctuation, 0.2 | Casing, 0.2 |
| --- | ---: | ---: | ---: |
| SponSpeech test, YouTube videos | 68.68 | **72.10** | 87.77 |
| Earnings-21, earnings calls | 65.27 | **73.76** | 90.48 |
| Earnings-21, output of three recognisers | 54.21–59.20 | **58.43–65.44** | 90.53–90.97 |
| Rev16, podcasts | 59.05 | **62.46** | 86.83 |
| CORAAL, casual interviews | 64.19 | **69.10** | 85.79 |

Edge-Punct-Casing, a 7.5 MB model for the same task, scores 60.18 for punctuation and 81.06 for casing on SponSpeech
test. It is about 1.4 times as fast on long text. All scores and their limits are in
[docs/results.md](https://github.com/Rxd3/recap-punct/blob/main/docs/results.md).

## Training

- **Base:** ELECTRA-small (Apache 2.0, licence text in `ELECTRA-LICENSE.txt`) with one output for punctuation and one for casing.
- **Careful transcripts:** 5.3 million words from 2,785 YouTube videos in YouTube-Commons.
- **Raw captions:** 40 million words from 15,691 more videos in YouTube-Commons, mostly automatic captions without
  punctuation. A larger model, [DeBERTa-v3-base](https://huggingface.co/microsoft/deberta-v3-base) (MIT licence), was trained on
  the careful transcripts and labelled them.
- **Settings:** 7 epochs with the defaults of `recap-punct train`, then 8-bit weights.
- **Credits:** all videos are marked Creative Commons Attribution. `sources.jsonl` lists each one with its channel and link, and 80 more that were only used to pick the best epoch.

## Limits

- English only. It does not add exclamation marks, colons, semicolons or dashes.
- Commas and question marks are its weakest marks. It can end a sentence too early, and the next word then gets a wrong capital.
- It makes more mistakes where a speech recogniser misheard words, and on podcasts.
- Many of its training labels came from another model, so it can repeat that model's mistakes.
- In a check of 30 careful transcripts used for training, 6 had faults, such as speaker names left in the text.
- It can change the meaning of a sentence by placing a mark wrongly. Check the text before legal, medical or
  other sensitive use.

## Files

SHA-256 of `model.onnx`: `ee00e7f5af5ecabdccc667462153ebc4d86af49017f019cb7f922405c9078bf7`
