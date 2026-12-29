# Training and benchmarking

## Data format

One JSON object per line:

```json
{"sample_id": "demo:train:video1-7", "tokens": ["is", "it", "late"], "punct_labels": ["O", "O", "QUESTION"], "case_labels": ["FIRST_UPPER", "LOWER", "LOWER"], "metadata": {"group_id": "video1"}}
```

- `tokens` are lowercase words. Each has one punctuation label, for the mark after it, and one casing label.
- Punctuation labels: `O`, `COMMA`, `PERIOD`, `QUESTION`. Casing labels: `LOWER`, `FIRST_UPPER`, `ALL_UPPER`.
- `sample_id` ends in the utterance's place in its recording. Neighbouring utterances are joined into
  passages, so that the model also learns from running speech.
- `group_id` names the recording. A recording must never be in both training and validation data.

Two optional files go with it: a list of sample IDs to use, one per line, and a mask file with lines such as
`{"sample_id": "demo:train:video1-7", "excluded_positions": [2]}` for words without a reliable casing label.

Any transcripts with trusted punctuation can be written in this format. Check their licence first: the published
model was tested on SponSpeech, which is CC BY-NC 4.0, so it was not used to train it.

## Build openly licensed training data

[YouTube-Commons](https://huggingface.co/datasets/PleIAs/YouTube-Commons) holds transcripts under CC BY 4.0. Most of
them are captions without punctuation, so only a small share is used.

```bash
recap-punct prepare data/youtube-commons/*.parquet --out data/open --exclude-videos test-videos.txt
```

`test-videos.txt` lists the video IDs of every validation and test set you will score on. The new folder holds
`train.jsonl`, `validation.jsonl`, their mask files, the reasons for dropped transcripts in `counts.json`, and
`sources.jsonl`. Publish `sources.jsonl` with the model: CC BY requires credit to the creators. Validation uses
channels that are not in the training data.

## Compare a small model with Edge-Punct-Casing

The commands expect your own files in the format above, here `data/train.jsonl`, `data/validation.jsonl` and
`data/test.jsonl`. The converted SponSpeech files behind the published scores are not included. ID and mask files
are optional; see `recap-punct train --help`. Lines are split with `\` for macOS and Linux; in PowerShell, write
each command on one line.

1. Install everything. For training on an NVIDIA card, first install PyTorch with the command from
   [pytorch.org](https://pytorch.org/get-started/locally/).

   ```bash
   pip install ".[train,bench]"
   ```

2. Download [Edge-Punct-Casing](https://github.com/k2-fsa/sherpa-onnx/releases/download/punctuation-models/sherpa-onnx-online-punct-en-2024-08-06.tar.bz2)
   and unpack it to `models/edge`, so that `models/edge/model.int8.onnx` exists.

3. Train.

   ```bash
   recap-punct train \
     --train data/train.jsonl \
     --validation data/validation.jsonl \
     --out runs/electra-small
   ```

4. Export it.

   ```bash
   recap-punct export runs/electra-small --out models/electra-small \
     --name "my model" --data-license "CC BY 4.0"
   ```

5. Compare on validation data while anything can still change, and on the test data once, at the end.

   ```bash
   recap-punct benchmark \
     --data data/test.jsonl \
     --system edge=models/edge --system recap=models/electra-small --json runs/test.json
   ```

## Reading the scores

- **punctuation:** the mean F1 of comma, full stop and question mark.
- **punctuation inside:** the same without the last word of each utterance or passage.
- **casing:** the mean F1 of the three casing labels, without masked words.
- **Intervals** come from resampling whole recordings 1,000 times.
