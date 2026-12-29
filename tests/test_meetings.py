from recap_punct.cli import main
from recap_punct.data import read_examples
from recap_punct.meetings import Turn, conversation, held_out, tidy

NITE = 'xmlns:nite="http://nite.sourceforge.net/"'


def test_tidy_removes_cut_off_words_and_loose_marks():
    assert tidy("I wan- wanna see the - the T_V_ , okay ?") == "I wanna see the the TV, okay?"
    assert tidy("wh- . A well-known one.") == "A well-known one."


def test_short_remarks_during_a_turn_are_left_out():
    speakers = {
        "A": [Turn(0, 2, "So we have a"), Turn(3, 6, "big plan."), Turn(9, 10, "Yes.")],
        "B": [Turn(2, 2.5, "Mm-hmm."), Turn(7, 8, "Do you like it?")],
    }
    assert conversation(speakers) == "So we have a big plan. Do you like it? Yes."


def words(items):
    rows = []
    for i, item in enumerate(items):
        punc = ' punc="true"' if item in ",.?" else ""
        rows.append(f'<w nite:id="w{i}"{punc}>{item}</w>')
    return f"<nite:root {NITE}>{''.join(rows)}</nite:root>"


def test_prepare_meetings(tmp_path):
    ami, heard, icsi = tmp_path / "ami", tmp_path / "heard", tmp_path / "icsi"
    for folder in (ami / "words", ami / "segments", heard / "ASR", icsi):
        folder.mkdir(parents=True)
    names = [f"ES20{n:02}a" for n in range(30)]
    said = "Well , we won . Did you like it ? ".split() * 10
    child = f'<nite:child href="x.words.xml#id(w0)..id(w{len(said) - 1})"/>'
    segment = f'<segment transcriber_start="1" transcriber_end="9">{child}</segment>'
    for name in names:
        (ami / "words" / f"{name}.A.words.xml").write_text(words(said))
        (ami / "segments" / f"{name}.A.segments.xml").write_text(
            f"<nite:root {NITE}>{segment}</nite:root>"
        )
        (heard / "ASR" / f"{name}.A.words.xml").write_text(
            words("Well we one Did you like it".split() * 10)
        )
    (icsi / "Bmr001.mrt").write_text(
        '<Meeting><Transcript><Segment StartTime="1" EndTime="2" Participant="me1">Uh, <Pause/>'
        ' I see.</Segment><Segment StartTime="3" EndTime="4" Participant="me1" DigitTask="true">'
        "one two</Segment></Transcript></Meeting>"
    )
    out = tmp_path / "out"
    sources = ["--ami", str(ami), "--ami-heard", str(heard), "--icsi", str(icsi)]
    assert main(["prepare-meetings", *sources, "--out", str(out)]) == 0
    training = read_examples(out / "train.jsonl", masks=out / "train.masks.jsonl")
    validation = read_examples(out / "validation.jsonl")
    assert {e.group for e in validation} == {n for n in names if held_out(n)} != set()
    assert not {e.group for e in training} & {e.group for e in validation}
    (seen,) = [e for e in training if e.group == "Bmr001"]
    assert seen.words == ("uh", "i", "see")
    example = next(e for e in training if e.id.startswith("ami-heard"))
    assert example.words[:4] == ("well", "we", "one", "did")
    assert [item.punct for item in example.labels[:3]] == ["COMMA", "O", "PERIOD"]
    assert 2 in example.case_masked
