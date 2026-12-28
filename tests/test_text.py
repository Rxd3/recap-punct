import pytest

from recap_punct.labels import WordLabel, apply_case, capitalise_sentences, case_of
from recap_punct.text import split_words, write_labels


def rewrite(text, *labels):
    return write_labels(text, split_words(text), [WordLabel(*label) for label in labels])


def words_of(text):
    return [word.model_input for word in split_words(text)]


def test_restores_marks_and_casing():
    text = "hello everyone how are you"
    plain = ("O", "LOWER")
    result = rewrite(
        text, ("O", "FIRST_UPPER"), ("COMMA", "LOWER"), plain, plain, ("QUESTION", "LOWER")
    )
    assert result == "Hello everyone, how are you?"


def test_whitespace_and_symbols_stay():
    text = "  one\n\n- two\t(three)  "
    assert rewrite(text, *[("O", "LOWER")] * 3) == text


def test_old_marks_are_replaced_in_place():
    assert (
        rewrite('He said "Stop."', *[("O", "LOWER")] * 2, ("QUESTION", "LOWER"))
        == 'he said "stop?"'
    )
    assert rewrite("(room five)", ("O", "LOWER"), ("PERIOD", "LOWER")) == "(room five)."


def test_marks_the_model_does_not_know_are_kept():
    assert rewrite("wait! now;", ("PERIOD", "LOWER"), ("COMMA", "LOWER")) == "wait! now;"


def test_mixed_casing_is_kept():
    assert rewrite("my iPhone", ("O", "FIRST_UPPER"), ("PERIOD", "LOWER")) == "My iPhone."


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Dr. Smith", ["dr.", "smith"]),
        ("the U.S. army", ["the", "u.s.", "army"]),
        ("$5.50, 3:30 50%", ["$5.50", "3:30", "50%"]),
        ("don't well-known", ["don't", "well-known"]),
        ("-- ... &", []),
        ("", []),
        ("café, naïve", ["café", "naïve"]),
    ],
)
def test_split_words(text, expected):
    assert words_of(text) == expected


def test_abbreviation_does_not_get_a_second_full_stop():
    assert rewrite("and so on etc.", *[("O", "LOWER")] * 3, ("PERIOD", "LOWER")) == "and so on etc."


def test_number_of_labels_must_match():
    with pytest.raises(ValueError, match="1 labels for 2 words"):
        rewrite("two words", ("O", "LOWER"))


@pytest.mark.parametrize(
    ("word", "label"),
    [
        ("I", "FIRST_UPPER"),
        ("NASA", "ALL_UPPER"),
        ("Hello", "FIRST_UPPER"),
        ("3rd", "LOWER"),
        ("7", "LOWER"),
    ],
)
def test_case_round_trip(word, label):
    assert case_of(word) == label
    assert apply_case(word.lower(), label) == word


def test_words_after_a_sentence_end_get_a_capital():
    labels = [("PERIOD", "LOWER"), ("COMMA", "LOWER"), ("QUESTION", "LOWER"), ("O", "ALL_UPPER")]
    fixed = capitalise_sentences(WordLabel(*label) for label in labels)
    assert [label.case for label in fixed] == ["LOWER", "FIRST_UPPER", "LOWER", "ALL_UPPER"]
    assert [label.punct for label in fixed] == [punct for punct, _ in labels]
