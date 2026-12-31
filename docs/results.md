# Results of RECAP small 0.2

RECAP small 0.2 restores punctuation more accurately than version 0.1 and Edge-Punct-Casing on all eight test
sets of longer passages, at the same size and speed as 0.1. It never trained on any of these sets. The model was
final before it was scored, once, on 31 December 2026.

All values are macro F1 in percent. Brackets hold 95% intervals from resampling whole recordings 1,000 times.

- **Punctuation** averages comma, full stop and question mark.
- **Casing** averages lowercase, first capital and all capitals.
- **Passages** are consecutive utterances joined to about 150 words. They are closest to a real transcript.

## Test sets

| Set | Speech | Recordings | Passages | Wrong words |
| --- | --- | ---: | ---: | ---: |
| SponSpeech test | YouTube videos | 153 | 4,228 | none |
| SponSpeech test_amb | YouTube videos | 314 | 4,639 | none |
| Earnings-21, human | Earnings calls | 29 | 1,442 | none |
| Earnings-21, Kaldi | The same calls, heard by a recogniser | 29 | 1,437 | 17% |
| Earnings-21, ESPnet | The same calls, heard by a recogniser | 29 | 1,482 | 18% |
| Earnings-21, Google | The same calls, heard by a recogniser | 29 | 1,389 | 19% |
| Rev16 | Podcasts | 13 | 945 | none |
| CORAAL | Casual interviews in African American English | 17 | 427 | none |

"Wrong words" is the word error rate against the human transcript. It includes differences in writing, such as
"2020" for "twenty twenty".

## Punctuation on passages

| Set | Edge-Punct-Casing | RECAP small 0.1 | RECAP small 0.2 | 0.2 minus 0.1 |
| --- | ---: | ---: | ---: | ---: |
| SponSpeech test | 60.18 (58.71–61.43) | 68.68 (66.90–70.29) | **72.10** (70.19–73.80) | +3.43 (2.80 to 4.00) |
| SponSpeech test_amb | 61.03 (59.71–62.22) | 68.33 (66.90–69.59) | **71.50** (69.88–72.87) | +3.17 (2.71 to 3.64) |
| Earnings-21, human | 56.78 (54.72–58.91) | 65.27 (63.44–67.30) | **73.76** (72.49–74.97) | +8.49 (6.97 to 9.87) |
| Earnings-21, Kaldi | 51.48 (48.72–54.13) | 58.62 (56.08–61.42) | **63.91** (61.19–66.48) | +5.29 (3.81 to 6.55) |
| Earnings-21, ESPnet | 51.42 (49.26–53.72) | 59.20 (56.81–61.80) | **65.44** (63.61–67.28) | +6.25 (4.93 to 7.53) |
| Earnings-21, Google | 48.70 (45.99–51.49) | 54.21 (51.45–57.02) | **58.43** (56.18–60.79) | +4.22 (3.26 to 5.17) |
| Rev16 | 52.05 (48.96–56.49) | 59.05 (56.00–63.19) | **62.46** (59.19–67.16) | +3.41 (2.59 to 4.28) |
| CORAAL | 55.09 (52.90–57.84) | 64.19 (61.82–66.87) | **69.10** (66.78–71.98) | +4.92 (4.31 to 5.52) |

## Casing on passages

| Set | Edge-Punct-Casing | RECAP small 0.1 | RECAP small 0.2 | 0.2 minus 0.1 |
| --- | ---: | ---: | ---: | ---: |
| SponSpeech test | 81.06 (76.89–84.19) | 86.58 (81.85–89.56) | **87.77** (82.98–90.73) | +1.20 (0.53 to 1.93) |
| SponSpeech test_amb | 79.99 (75.64–83.86) | 88.47 (86.27–90.02) | **89.33** (87.13–90.85) | +0.86 (0.47 to 1.30) |
| Earnings-21, human | 70.16 (68.09–72.50) | 89.41 (88.50–90.13) | **90.48** (89.52–91.32) | +1.07 (0.27 to 1.93) |
| Earnings-21, Kaldi | 68.95 (66.41–71.92) | 90.00 (89.15–90.78) | **90.65** (89.35–91.80) | +0.65 (−0.30 to 1.44) |
| Earnings-21, ESPnet | 67.24 (65.00–69.80) | 89.68 (88.61–90.71) | **90.53** (89.30–91.62) | +0.85 (0.04 to 1.55) |
| Earnings-21, Google | 86.06 (84.49–87.36) | 90.40 (89.57–91.16) | **90.97** (89.79–91.95) | +0.57 (−0.33 to 1.33) |
| Rev16 | 69.52 (67.29–72.05) | 84.27 (80.96–87.43) | **86.83** (84.11–89.53) | +2.56 (1.44 to 3.70) |
| CORAAL | 64.15 (62.15–66.52) | 82.59 (78.42–85.97) | **85.79** (82.74–88.56) | +3.19 (1.94 to 4.59) |

## Punctuation on single utterances

| Set | Edge-Punct-Casing | RECAP small 0.1 | RECAP small 0.2 | 0.2 minus 0.1 |
| --- | ---: | ---: | ---: | ---: |
| SponSpeech test | 56.20 | 72.98 | **76.17** | +3.19 (2.64 to 3.75) |
| SponSpeech test_amb | 58.31 | 71.55 | **74.52** | +2.97 (2.56 to 3.39) |
| Earnings-21, human | 49.77 | 77.14 | **81.67** | +4.54 (3.37 to 5.60) |
| Earnings-21, Kaldi | 45.57 | 70.44 | **73.49** | +3.05 (1.78 to 4.14) |
| Earnings-21, ESPnet | 45.30 | 71.07 | **74.67** | +3.60 (2.58 to 4.62) |
| Earnings-21, Google | 42.58 | 66.12 | **68.18** | +2.05 (1.09 to 2.93) |
| Rev16 | 47.01 | 67.07 | 67.11 | +0.03 (−1.05 to 0.90) |
| CORAAL | 50.69 | 70.30 | **72.16** | +1.86 (1.06 to 2.47) |

Utterances mostly end with a sentence, so their last mark is easy to guess. On Rev16 podcasts, 0.2 is no better
than 0.1 here.

## Each mark, on passages

F1 of comma / full stop / question mark.

| Set | Edge-Punct-Casing | RECAP small 0.1 | RECAP small 0.2 |
| --- | ---: | ---: | ---: |
| SponSpeech test | 58.4 / 64.3 / 57.8 | 66.0 / 70.8 / 69.3 | 69.4 / 72.6 / 74.3 |
| SponSpeech test_amb | 57.3 / 65.6 / 60.3 | 64.9 / 71.4 / 68.7 | 68.6 / 73.0 / 72.9 |
| Earnings-21, human | 60.2 / 63.2 / 47.0 | 65.7 / 72.6 / 57.6 | 78.0 / 75.4 / 67.8 |
| Earnings-21, Kaldi | 54.6 / 59.1 / 40.7 | 59.6 / 66.7 / 49.6 | 68.1 / 68.8 / 54.9 |
| Earnings-21, ESPnet | 54.5 / 59.2 / 40.5 | 59.0 / 66.6 / 52.0 | 68.6 / 68.9 / 58.9 |
| Earnings-21, Google | 44.7 / 60.5 / 40.8 | 49.3 / 65.8 / 47.5 | 53.4 / 67.8 / 54.1 |
| Rev16 | 49.6 / 60.2 / 46.3 | 56.6 / 65.6 / 54.9 | 61.4 / 67.4 / 58.5 |
| CORAAL | 51.5 / 63.1 / 50.7 | 60.1 / 70.7 / 61.8 | 67.1 / 73.3 / 66.9 |

## Size and speed

| Model | File | Words per second, utterances | Words per second, passages |
| --- | ---: | ---: | ---: |
| Edge-Punct-Casing (int8) | 7.5 MB | 6,035 | 10,280 |
| RECAP small 0.1 (int8) | 15.0 MB | 7,255 | 7,216 |
| **RECAP small 0.2** (int8) | 15.0 MB | 7,276 | 7,248 |

Measured on validation data with one CPU thread of an Intel i7-13700H.

## What was tried

These are averages over seven development sets, which share no recordings with the test sets. Each model was
trained once, so differences of a few tenths mean little.

| Model | File | Punctuation, passages | Casing, passages |
| --- | ---: | ---: | ---: |
| RECAP small 0.1 | 15.0 MB | 63.33 | 87.58 |
| Small model with a teacher, 4 epochs | 15.0 MB | 67.09 | 88.38 |
| **The same, 7 epochs (0.2)** | 15.0 MB | 67.14 | 88.74 |
| MiniLM-L12 with a teacher, 4 epochs | 34.7 MB | 67.07 | 89.37 |
| The teacher, DeBERTa-v3-base | not exported | 69.72 | 89.69 |

Two other ideas made punctuation worse without a teacher and were dropped: imitating recogniser errors in the
training text, and adding the AMI and ICSI meeting transcripts. The models left out more commas.

## Limits of this comparison

- The four Earnings-21 sets hold the same 29 calls, and the two SponSpeech sets share 25 videos, so they do not
  confirm each other independently. Rev16 has only 13 recordings.
- The SponSpeech test sets were also used once to score 0.1. The other sets were new to every model.
- Recogniser output was tested on earnings calls only. The recognisers date from 2021 or before.
- The model was trained once. The intervals cover the choice of recordings, not another training run.
- The video IDs of SponSpeech were kept out of the training data. The podcasts, calls and interviews have no video
  IDs to compare, so an overlap there is unlikely but was not checked.

The scoring is described in [training.md](training.md). The converted test files are not part of this repository.
SponSpeech is by [Liu and Beigi (2024)](https://arxiv.org/abs/2409.11241), CC BY-NC 4.0. Earnings-21 and Rev16
(CC BY-SA 4.0) and the CORAAL transcripts (CC BY-NC-SA 4.0) come from
[Rev's speech-datasets](https://github.com/revdotcom/speech-datasets).
