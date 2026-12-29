import numpy as np
import pytest
from helpers import example

from recap_punct.corpus import (
    SURE,
    Corpus,
    Noise,
    P,
    Pieces,
    add_errors,
    labels_of,
    merge,
    random_spans,
    reading_windows,
    select,
    with_teacher,
)
from recap_punct.encoding import SpecialIds
from recap_punct.sounds import similar_words

TALK = [example(v, n, "one two three four five six seven") for v in "ab" for n in range(60)]


class Letters:
    """A tokenizer that makes one subword of each letter."""

    def token_to_id(self, token):
        return 0

    def encode_batch(self, words, add_special_tokens):
        return [type("Item", (), {"ids": [ord(c) for c in word]}) for word in words]


def text_of(corpus):
    return [corpus.vocab[i] for i in corpus.words]


def test_examples_become_texts_and_survive_saving(tmp_path):
    corpus = Corpus.from_examples(TALK)
    assert corpus.starts.tolist() == [0, 420, 840]
    corpus.save(tmp_path / "c.npz")
    loaded = Corpus.load(tmp_path / "c.npz")
    assert text_of(loaded) == [w for e in TALK for w in e.words]
    assert labels_of(loaded.targets[:7]) == list(TALK[0].labels)
    assert loaded.ends.sum() == len(TALK)


def test_merge_and_select():
    corpus = merge([Corpus.from_texts([["x", "one"]]), Corpus.from_examples(TALK)])
    assert text_of(corpus)[:4] == ["x", "one", "one", "two"]
    only = select(corpus, np.array([False, True, False]))
    assert only.starts.tolist() == [0, 420]
    assert text_of(only) == [w for e in TALK[:60] for w in e.words]


def test_random_spans_keep_every_word_and_cut_inside_sentences():
    corpus = Corpus.from_examples(TALK)
    spans = random_spans(corpus, np.random.default_rng(3), max_words=30, whole=0.0)
    assert np.concatenate([np.arange(a, b) for a, b in spans]).tolist() == list(range(840))
    assert not corpus.ends[spans[:, 1] - 1].all()
    whole = random_spans(corpus, np.random.default_rng(3), whole=1.0)
    assert (whole[:, 1] - whole[:, 0] == 7).all()


def test_batches_hold_the_subwords_of_their_words():
    corpus = Corpus.from_texts([["ab", "c", "def"], ["g"]])
    pieces = Pieces(corpus, Letters(), limit=4)
    assert pieces.fit(np.array([[0, 3]])).tolist() == [[0, 2], [2, 3]]
    ids, mask = pieces.batch(np.array([[0, 2], [3, 4]]), SpecialIds(1, 2, 0))
    assert ids.tolist() == [[1, 97, 98, 99, 2], [1, 103, 2, 0, 0]]
    assert mask.sum(1).tolist() == [5, 3]
    assert pieces.first(0, 2).tolist() == [1, 3]
    _, kept = reading_windows(corpus, pieces, overlap=1)
    assert np.concatenate([np.arange(a, b) for a, b in kept]).tolist() == [0, 1, 2, 3]


def test_teacher_fills_unknown_targets_and_softens_known_ones():
    corpus = Corpus.from_examples(TALK[:1])
    corpus.targets[2, P:] = 0
    scores = np.tile(np.array([0.5, 0.5, 0, 0, 0.2, 0.8, 0], dtype=np.float32), (7, 1))
    mixed = with_teacher(corpus, scores, trust=0.5)
    assert mixed.targets[1, :2].tolist() == [191, 64]
    assert mixed.targets[2, P:].tolist() == [51, 204, 0]


def test_errors_keep_texts_and_marks():
    corpus = Corpus.from_examples(TALK)
    similar = np.full((len(corpus.vocab), 1), corpus.vocab.index("one"), dtype=np.int32)
    noise = Noise(clean_texts=0, max_rate=0.6)
    noisy = add_errors(corpus, similar, np.random.default_rng(5), noise)
    assert len(noisy.starts) == 3 and noisy.starts[-1] == len(noisy) != len(corpus)
    assert noisy.words.max() < len(noisy.vocab)
    # A deleted sentence end moves to the word before it, unless that word is one as well.
    before, after = ((c.targets[:, 2] == SURE).sum() for c in (corpus, noisy))
    assert 0.95 * before <= after <= before
    assert (noisy.targets[:, P:].max(1) == 0).any()
    starts = np.flatnonzero(noisy.targets[:-1, 2] == SURE) + 1
    assert (noisy.targets[starts, P] == 0).all()
    clean = add_errors(corpus, similar, np.random.default_rng(5), Noise(clean_texts=1))
    assert text_of(clean) == text_of(corpus)


def test_similar_words():
    sounds = {"one": ("W", "AH", "N"), "won": ("W", "AH", "N"), "run": ("R", "AH", "N")}
    vocab = ["one", "won", "run", "table", "x"]
    table = similar_words(vocab, np.full(5, 50), {**sounds, "table": ("T", "EY")}, choices=30)
    assert set(table[0]) == {1, 2}
    assert set(table[3]) == set(table[4]) == {-1}


@pytest.mark.parametrize("joined", [True, False])
def test_from_examples_can_keep_examples_apart(joined):
    assert len(Corpus.from_examples(TALK, joined=joined).starts) == (3 if joined else 121)
