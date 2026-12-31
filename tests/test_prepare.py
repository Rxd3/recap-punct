import json

import pytest

from recap_punct.cli import main
from recap_punct.data import read_examples
from recap_punct.prepare import Limits, Transcript, clean, label, prepare, problem, utterances

CC = "Creative Commons Attribution license (reuse allowed)"
GOOD = (
    "Well, I like tea. Do you like it or not? We drink it here, in the old house, every day. " * 8
)


def marks(text):
    return [item.punct for item in label("x", "x", text).labels]


def test_clean_removes_what_was_not_spoken():
    raw = ">> HOST: Hello&amp;nbsp;there.[Music] It&#39;s 01:02:03 late.Now (audience laughs) go."
    assert clean(raw) == "Hello there. It's late. Now go."


def test_clean_removes_repeated_speaker_names_only():
    talk = "John Lee: Hi. Ann: Hello. John Lee: One thing: rest. Ann: Yes. John Lee: Bye. Ann: Bye."
    assert clean(talk) == "Hi. Hello. One thing: rest. Yes. Bye. Bye."
    assert clean("Remember: be kind. Note: go. Note: stay. Note: sit.").count(":") == 4


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Stop! Now; or never.", ["PERIOD", "PERIOD", "O", "PERIOD"]),
        ("One: two - three — four", ["COMMA", "COMMA", "COMMA", "O"]),
        ("So... we wait...", ["O", "O", "PERIOD"]),
        ('He said, "Go?" (Yes.)', ["O", "COMMA", "QUESTION", "PERIOD"]),
        ("Dr. Lee lives in the U.S.", ["O", "O", "O", "O", "O", "PERIOD"]),
        ("a well-known 3.5% rise", ["O", "O", "O", "O"]),
    ],
)
def test_marks(text, expected):
    assert marks(text) == expected


def test_mixed_casing_is_masked():
    example = label("x", "x", "My iPhone from NASA.")
    assert example.case_masked == {1}
    assert example.labels[3].case == "ALL_UPPER"


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (GOOD, None),
        ("Too short.", "short"),
        (GOOD.replace(".", "").replace("?", ""), "sentence ends"),
        (GOOD.replace(",", ""), "commas"),
        (GOOD.lower(), "capitals"),
        (GOOD.upper(), "capitals"),
        (GOOD.replace("I like", "i like"), "lowercase i"),
        (GOOD.replace("Do you", "do you"), "lowercase sentence starts"),
    ],
)
def test_careful_writing_is_kept(text, reason):
    assert problem(label("x", "x", clean(text)), Limits()) == reason


def test_utterances_end_with_sentences_and_drop_the_cut_off_end():
    pieces = utterances(label("v", "v", "One two. Three four. Five six. Seven"), 4)
    assert [len(p.words) for p in pieces] == [4]
    assert pieces[0].labels[-1].punct == "PERIOD"


def transcripts():
    for n in range(40):
        yield Transcript(f"v{n:02}", f"channel{n // 2}", f"Video {n}. {GOOD}", license=CC)
    yield Transcript("v01", "other", f"Again. {GOOD}", license=CC)
    yield Transcript("copy", "other", f"Video 1. {GOOD}", license=CC)
    yield Transcript("closed", "other", f"Mine. {GOOD}", license="All rights reserved")
    yield Transcript("secret", "other", f"Test. {GOOD}", license=CC)


def test_prepare(tmp_path):
    out = tmp_path / "out"
    limits = Limits(channel_words=200, validation_share=0.3)
    counts = prepare(
        transcripts(), out, source="demo", excluded=frozenset({"secret"}), limits=limits
    )
    assert counts["dropped: duplicate"] == 2
    assert counts["dropped: licence"] == counts["dropped: excluded video"] == 1
    training = read_examples(out / "train.jsonl", masks=out / "train.masks.jsonl")
    validation = read_examples(out / "validation.jsonl", masks=out / "validation.masks.jsonl")
    assert sum(len(e.words) for e in training) == counts["train words"]
    sources = [json.loads(line) for line in (out / "sources.jsonl").read_text().splitlines()]
    assert {s["video"] for s in sources} == {e.group for e in training + validation}
    channels = {
        split: {s["channel"] for s in sources if s["split"] == split}
        for split in ("train", "validation")
    }
    assert channels["train"] and channels["validation"]
    assert not channels["train"] & channels["validation"]


def test_prepare_command_reads_youtube_commons(tmp_path, capsys):
    pa = pytest.importorskip("pyarrow")
    from pyarrow import parquet

    rows = [
        {
            "video_id": f"v{n}",
            "channel_id": f"c{n}",
            "channel": "C",
            "title": "T",
            "video_link": "L",
            "license": CC,
            "text": f"Video {n}. {GOOD}",
            "original_language": "en",
            "transcription_language": "fr" if n == 0 else "en",
        }
        for n in range(4)
    ]
    parquet.write_table(pa.Table.from_pylist(rows), tmp_path / "a.parquet")
    (tmp_path / "skip.txt").write_text("v1\n")
    arguments = [str(tmp_path / "a.parquet"), "--out", str(tmp_path / "out")]
    assert main(["prepare", *arguments, "--exclude-videos", str(tmp_path / "skip.txt")]) == 0
    counts = json.loads(capsys.readouterr().out)
    assert counts["dropped: excluded video"] == 1
    assert counts["channels"] == 2
    credit = json.loads((tmp_path / "out" / "sources.jsonl").read_text().splitlines()[0])
    assert credit["link"] == "https://www.youtube.com/watch?v=v2"


def test_raw_captions_are_collected_for_a_teacher(tmp_path):
    from recap_punct.corpus import Corpus

    raw = GOOD.lower().replace(".", "").replace(",", "").replace("?", "") * 4
    items = [Transcript(f"c{n}", f"raw{n}", f"video {n} {raw}", license=CC) for n in range(9)]
    limits = Limits(validation_share=0.0, caption_words=400)
    out = tmp_path / "out"
    counts = prepare([*transcripts(), *items], out, source="demo", limits=limits, captions=1500)
    assert counts["caption transcripts"] == 4
    captions = Corpus.load(out / "captions.npz")
    assert len(captions) == counts["caption words"] == 1600
    assert len((out / "captions.sources.jsonl").read_text().splitlines()) == 4
    assert not captions.targets.any()
