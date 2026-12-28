import pytest
from helpers import example

from recap_punct.benchmark import labels_from_text, open_system, run, to_markdown


class Fixed:
    size_bytes = 1_000_000

    def __init__(self, name, perfect):
        self.name, self._perfect = name, perfect

    def predict(self, texts):
        return [
            labels_from_text(
                words, " ".join(words).capitalize() + "." if self._perfect else " ".join(words)
            )
            for words in texts
        ]


def test_labels_from_text():
    labels = labels_from_text("i met u.s. staff ok".split(), "I met U.S., staff OK?")
    assert [label.punct for label in labels] == ["O", "O", "COMMA", "O", "QUESTION"]
    assert [label.case for label in labels] == [
        "FIRST_UPPER",
        "LOWER",
        "ALL_UPPER",
        "LOWER",
        "ALL_UPPER",
    ]


@pytest.mark.parametrize("restored", ["one", "one 2"])
def test_tools_that_change_words_are_refused(restored):
    with pytest.raises(ValueError, match="the tool"):
        labels_from_text(["one", "two"], restored)


def test_report_compares_with_the_first_system():
    examples = [example(video, 1, "this is a sentence") for video in "abc"]
    report = run(examples, [Fixed("weak", False), Fixed("strong", True)], resamples=100)
    text = to_markdown(report)
    assert report["utterances"]["versus_first"][0]["punctuation"]["difference"] > 0
    assert "strong minus weak" in text
    assert "1.0 MB" in text


def test_unknown_system():
    with pytest.raises(ValueError, match="expected <kind>=<folder>"):
        open_system("other=x")
