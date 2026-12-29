# Results of RECAP small 0.1

RECAP small restores punctuation and casing more accurately than Edge-Punct-Casing on both SponSpeech test
sets. It never trained on SponSpeech. Each test set was scored once, on 29 December 2026, after the model was final.

All values are macro F1 in percent. Brackets hold 95% intervals from resampling whole videos 1,000 times.

- **Punctuation** averages comma, full stop and question mark.
- **Inside** leaves out the last word of each text. That word usually ends a sentence, so it is easy to guess.
- **Casing** averages lowercase, first capital and all capitals.

Passages are consecutive utterances joined to about 150 words. They are closest to a real transcript.

## Test

| Setting | Model | Punctuation | Inside | Casing |
| --- | --- | ---: | ---: | ---: |
| 12,321 utterances | Edge-Punct-Casing | 56.20 (54.55–57.56) | 57.04 (54.96–58.78) | 82.35 (78.27–85.57) |
| 12,321 utterances | **RECAP small** | **72.98** (71.24–74.46) | **62.20** (59.92–63.92) | **87.82** (83.06–90.71) |
| 4,228 passages | Edge-Punct-Casing | 60.18 (58.71–61.43) | 61.29 (59.84–62.58) | 81.06 (76.89–84.19) |
| 4,228 passages | **RECAP small** | **68.68** (66.90–70.29) | **67.71** (65.99–69.20) | **86.58** (81.85–89.56) |

## test_amb, the second test set

| Setting | Model | Punctuation | Inside | Casing |
| --- | --- | ---: | ---: | ---: |
| 12,734 utterances | Edge-Punct-Casing | 58.31 (57.04–59.54) | 59.23 (57.64–60.70) | 80.85 (76.36–84.90) |
| 12,734 utterances | **RECAP small** | **71.55** (70.02–72.84) | **63.44** (61.80–64.86) | **89.30** (87.13–90.89) |
| 4,639 passages | Edge-Punct-Casing | 61.03 (59.71–62.22) | 61.90 (60.40–63.18) | 79.99 (75.64–83.86) |
| 4,639 passages | **RECAP small** | **68.33** (66.90–69.59) | **67.65** (66.11–68.99) | **88.47** (86.27–90.02) |

## RECAP small minus Edge-Punct-Casing, in points

| Set | Punctuation | Inside | Casing |
| --- | ---: | ---: | ---: |
| Test, utterances | +16.79 (15.44 to 18.07) | +5.16 (3.91 to 6.27) | +5.48 (3.48 to 7.72) |
| Test, passages | +8.50 (7.62 to 9.37) | +6.42 (5.60 to 7.24) | +5.52 (3.69 to 7.70) |
| test_amb, utterances | +13.24 (11.94 to 14.56) | +4.21 (3.27 to 5.16) | +8.45 (4.45 to 12.84) |
| test_amb, passages | +7.30 (6.57 to 8.07) | +5.75 (5.07 to 6.48) | +8.48 (4.82 to 12.68) |

## Each mark and casing class, on test passages

| Model | Comma | Full stop | Question mark | Lowercase | First capital | All capitals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Edge-Punct-Casing | 58.45 | 64.28 | 57.81 | 97.71 | 80.54 | 64.92 |
| **RECAP small** | 65.97 | 70.77 | 69.29 | 97.99 | 82.43 | 79.32 |

Most of the casing lead comes from words in all capitals, such as FBI.

## Size and speed

| Model | File | Words per second, utterances | Words per second, passages |
| --- | ---: | ---: | ---: |
| Edge-Punct-Casing (int8) | 7.5 MB | 5,446 | 9,781 |
| **RECAP small** (int8) | 15.0 MB | 6,243 | 6,333 |

Measured on validation data with one CPU thread of an Intel i7-13700H.

## Limits of this comparison

- The test data comes from one source. Other kinds of speech, and real speech-recognition output with wrong
  words, are untested.
- The two test sets share 25 videos, so they do not confirm each other independently.
- The model was trained once. The intervals cover the choice of videos, not another training run.
- SponSpeech validation data was used to choose between two versions of the model. The test data was not.
- Training on the same source as the test does better: the same kind of model trained on SponSpeech
  scores 71.04 on test passages. It is not published, because SponSpeech is non-commercial.

The scoring is described in [training.md](training.md). The converted test files are not part of this repository.
SponSpeech is by [Liu and Beigi (2024)](https://arxiv.org/abs/2409.11241), CC BY-NC 4.0.
