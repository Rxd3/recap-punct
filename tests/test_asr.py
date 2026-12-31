import pytest

from recap_punct.asr import align, build_test, error_rate, heard_words, transfer
from recap_punct.data import passages, read_examples
from recap_punct.prepare import label


def moved(written, heard):
    example, counts = transfer(label("x", "x", written), heard.split(), "y")
    names = {"O": "", "COMMA": ",", "PERIOD": ".", "QUESTION": "?"}
    marked = [w + names[item.punct] for w, item in zip(example.words, example.labels, strict=True)]
    return " ".join(marked), example, counts


def test_align_finds_a_shortest_path():
    assert align("a b c".split(), "a x c d".split()) == [(0, 0), (1, 1), (2, 2), (None, 3)]
    assert align(["a", "b"], []) == [(0, None), (1, None)]
    assert align([], ["a"]) == [(None, 0)]


@pytest.mark.parametrize(
    ("written", "heard", "expected"),
    [
        ("Well, we won. Did you?", "well we one did you", "well, we one. did you?"),
        (
            "We sold it, really. Then we left.",
            "we sold it then we left",
            "we sold it. then we left.",
        ),
        ("It was 2020. We left.", "it was twenty twenty we left", "it was twenty twenty. we left."),
        ("We won. We left.", "we won uh we left", "we won. uh we left."),
    ],
)
def test_marks_follow_the_heard_words(written, heard, expected):
    assert moved(written, heard)[0] == expected


def test_casing_of_wrong_words_is_masked_and_new_sentence_starts_get_a_capital():
    _, example, counts = moved("Hi Ann. So we left.", "hi and we left")
    assert example.case_masked == {1}
    assert example.labels[2].case == "FIRST_UPPER"
    assert error_rate(counts) == pytest.approx(2 / 5)


def test_heard_words_have_no_marks():
    assert heard_words("Hello, U.S. fans. It's 3.5%!") == ["hello", "u.s", "fans", "it's", "3.5%"]


def test_build_test_keeps_recordings_apart(tmp_path):
    head = "token|speaker|ts|endTs|punctuation|case|tags\n"
    for folder in ("ref", "sys"):
        (tmp_path / folder).mkdir()
        for n in range(12):
            words = "Well|0|||,|UC|\n<laugh>|0||||LC|\nwe|0||||LC|\nwon|0|||.|LC|\n" * 60
            text = words if folder == "ref" else words.replace("won|0|||.", "one|0|||")
            (tmp_path / folder / f"r{n}.nlp").write_text(head + text)
    out = tmp_path / "out"
    report = build_test(tmp_path / "ref", {"kaldi": tmp_path / "sys"}, out, source="demo")
    assert report["kaldi"]["word_error_rate"] == pytest.approx(1 / 3, abs=1e-3)
    groups = []
    for split in ("dev", "test"):
        file = out / f"kaldi.{split}.jsonl"
        examples = read_examples(file, masks=file.with_suffix(".masks.jsonl"))
        assert passages(examples)[0].labels[2].punct == "PERIOD"
        groups.append({e.group for e in examples})
    assert groups[0] and groups[1] and not groups[0] & groups[1]
