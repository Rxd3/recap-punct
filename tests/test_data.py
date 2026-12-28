import json
import random

import pytest
from helpers import example, write_jsonl

from recap_punct.data import DataError, consecutive_runs, passages, read_examples, training_mix

TALK = [example("vid-a", n, f"this is part {n} of the talk") for n in (1, 2, 3, 5)]


def test_read_with_ids_and_masks(tmp_path):
    data = write_jsonl(tmp_path / "d.jsonl", TALK)
    ids = tmp_path / "keep.ids"
    ids.write_text(TALK[1].id + "\n")
    masks = tmp_path / "masks.jsonl"
    masks.write_text(json.dumps({"sample_id": TALK[1].id, "excluded_positions": [2]}) + "\n")
    (only,) = read_examples(data, ids, masks)
    assert only.words == TALK[1].words
    assert only.case_masked == {2}


def test_missing_id_is_an_error(tmp_path):
    data = write_jsonl(tmp_path / "d.jsonl", TALK)
    ids = tmp_path / "keep.ids"
    ids.write_text("demo:train:other-1\n")
    with pytest.raises(DataError, match="0 of the 1"):
        read_examples(data, ids)


def test_bad_records_name_their_line(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text('{"tokens": []}\n')
    with pytest.raises(DataError, match="d.jsonl line 1"):
        read_examples(path)


def test_runs_stop_at_missing_utterances():
    runs = consecutive_runs(reversed(TALK))
    assert [[e.id[-1] for e in run] for run in runs] == [["1", "2", "3"], ["5"]]


def test_passages_keep_every_word():
    joined = passages(TALK, min_words=10)
    assert [len(p.words) for p in joined] == [14, 7, 7]
    assert joined[0].labels == TALK[0].labels + TALK[1].labels


def test_training_mix_keeps_every_word_and_cuts_inside_sentences():
    talk = [example("v", n, "one two three four five six seven") for n in range(60)]
    mix = training_mix(talk, random.Random(3), max_words=30, whole=0.0)
    assert sum(len(e.words) for e in mix) == 60 * 7
    assert any(e.labels[-1].punct == "O" for e in mix)
    assert max(len(e.words) for e in mix) <= 30
