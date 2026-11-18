import numpy as np
import pandas as pd
import pytest

from confdpo.pairs import build_group_examples, build_pair_examples, eligible_pair_count


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"seq": [f"S{i}" for i in range(40)], "label": rng.normal(0, 1, 40)})


def test_pairs_respect_gap_and_orientation(frame):
    ex = build_pair_examples(frame, 200, 0.5, np.random.default_rng(1))
    assert len(ex) == 200
    for e in ex:
        assert e.labels[0] - e.labels[1] >= 0.5, "index 0 must be the winner"
        assert e.seqs[0] != e.seqs[1]


def test_pairs_labels_match_their_sequences(frame):
    lookup = dict(zip(frame["seq"], frame["label"]))
    for e in build_pair_examples(frame, 50, 0.3, np.random.default_rng(2)):
        assert [lookup[s] for s in e.seqs] == pytest.approx(list(e.labels))


def test_pairs_are_deterministic_given_a_seed(frame):
    a = build_pair_examples(frame, 30, 0.5, np.random.default_rng(7))
    b = build_pair_examples(frame, 30, 0.5, np.random.default_rng(7))
    assert a == b


def test_pairs_only_use_the_frame_they_are_given(frame):
    train, val = frame.iloc[:30], frame.iloc[30:]
    seen = {s for e in build_pair_examples(train, 300, 0.2, np.random.default_rng(3)) for s in e.seqs}
    assert seen <= set(train["seq"]) and not (seen & set(val["seq"]))


def test_no_eligible_pairs_is_an_error(frame):
    with pytest.raises(ValueError, match="no pairs"):
        build_pair_examples(frame, 5, 100.0, np.random.default_rng(0))
    with pytest.raises(ValueError, match="min_gap must be > 0"):
        build_pair_examples(frame, 5, 0.0, np.random.default_rng(0))


def test_larger_gap_means_fewer_pairs(frame):
    assert eligible_pair_count(frame, 1.0) < eligible_pair_count(frame, 0.2)


def test_groups_have_k_distinct_members_and_enough_spread(frame):
    for e in build_group_examples(frame, 50, 4, 0.5, np.random.default_rng(4)):
        assert len(set(e.seqs)) == 4
        assert max(e.labels) - min(e.labels) >= 0.5


def test_groups_error_when_spread_is_unreachable(frame):
    with pytest.raises(ValueError, match="could not draw"):
        build_group_examples(frame, 1, 3, 50.0, np.random.default_rng(0))
