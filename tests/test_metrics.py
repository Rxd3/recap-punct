import pytest
from helpers import example

from recap_punct.labels import WordLabel
from recap_punct.metrics import compare, score

EXAMPLES = [
    example("a", 1, "well this is fine", {0: "COMMA"}),
    example("b", 1, "is it", {1: "QUESTION"}),
    example("c", 1, "yes it is"),
]
GOLD = [list(e.labels) for e in EXAMPLES]
SILENT = [[WordLabel("O", "LOWER")] * len(e.words) for e in EXAMPLES]


def test_perfect_predictions():
    report = score(EXAMPLES, GOLD, resamples=100)
    assert report["punctuation"]["macro_f1"] == 1
    assert report["punctuation"]["words"] == 9
    assert report["punctuation_inside"]["words"] == 6


def test_hand_worked_score():
    predicted = [list(labels) for labels in GOLD]
    predicted[1][1] = WordLabel("PERIOD", "LOWER")  # the question mark becomes a full stop
    report = score(EXAMPLES, predicted, resamples=100)["punctuation"]
    assert report["class_f1"]["PERIOD"] == pytest.approx(0.8)  # 2 hits, 1 false alarm
    assert report["class_f1"]["QUESTION"] == 0
    assert report["macro_f1"] == pytest.approx((1 + 0.8 + 0) / 3)


def test_comparison_direction_and_identity():
    better = compare(EXAMPLES, SILENT, GOLD, resamples=100)["punctuation"]
    assert better["difference"] == 1
    same = compare(EXAMPLES, GOLD, GOLD, resamples=100)["casing"]
    assert same == {"difference": 0, "interval": [0, 0]}


def test_wrong_number_of_labels_is_refused():
    with pytest.raises(ValueError, match="labels for"):
        score(EXAMPLES, [labels[1:] for labels in GOLD])
