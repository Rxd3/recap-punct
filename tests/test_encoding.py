import random

import pytest

from recap_punct.encoding import SpecialIds, join_pieces, plan_windows


def test_windows_cover_every_word_once_and_fit():
    rng = random.Random(1)
    for _ in range(300):
        lengths = [rng.randint(1, 6) for _ in range(rng.randint(0, 120))]
        limit, overlap = rng.randint(6, 40), rng.randint(0, 20)
        windows = plan_windows(lengths, limit, overlap)
        kept = [word for w in windows for word in range(w.keep_start, w.keep_end)]
        assert kept == list(range(len(lengths)))
        for w in windows:
            assert w.start <= w.keep_start <= w.keep_end <= w.end
            assert sum(lengths[w.start : w.end]) <= limit


def test_inner_window_edges_are_not_used():
    windows = plan_windows([1] * 100, 40, 20)
    assert all(w.keep_end < w.end for w in windows[:-1])
    assert all(w.keep_start > w.start for w in windows[1:])


def test_word_longer_than_a_window_is_refused():
    with pytest.raises(ValueError, match="longer than a window"):
        plan_windows([9], 8, 0)


def test_join_pieces_marks_first_subwords():
    assert join_pieces([[7, 8], [9]], SpecialIds(1, 2, 0)) == ([1, 7, 8, 9, 2], [1, 3])
