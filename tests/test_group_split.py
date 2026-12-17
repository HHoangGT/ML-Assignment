import numpy as np
import pytest

from group_split import (
    hold_out_bursts,
    hold_out_images,
    hold_out_sessions,
    in_metadata_order,
    mean_interval,
    predict_from_metadata,
)

RNG = np.random.default_rng(0)
SESSIONS = RNG.integers(0, 30, 3000)
LABELS = (SESSIONS + RNG.integers(0, 3, 3000)) % 5  # every session shows 3 of the 5 classes
BURSTS = np.unique(np.stack([SESSIONS, LABELS, RNG.integers(0, 20, 3000)]), axis=1, return_inverse=True)[1]


def session_test(seed: int) -> np.ndarray:
    return hold_out_sessions(LABELS, SESSIONS, 0.2, 0.02, (0.05, 0.5), seed)


def test_held_out_sessions_are_whole_and_contain_every_class_within_the_bounds() -> None:
    for seed in range(5):
        test = session_test(seed)
        train = np.setdiff1d(np.arange(len(LABELS)), test)
        assert not np.intersect1d(SESSIONS[train], SESSIONS[test]).size
        share = np.bincount(LABELS[test]) / np.bincount(LABELS)
        assert 0.05 <= share.min() and share.max() <= 0.5
        assert 0.18 <= len(test) / len(LABELS) <= 0.22
    assert len({tuple(session_test(seed)) for seed in range(5)}) == 5


def test_the_other_arms_hold_out_the_class_counts_of_the_session_arm() -> None:
    counts = np.bincount(LABELS[session_test(0)])
    images = hold_out_images(LABELS, counts, seed=0)
    bursts = hold_out_bursts(LABELS, BURSTS, counts, seed=0)
    assert (np.bincount(LABELS[images]) == counts).all()
    assert (np.abs(np.bincount(LABELS[bursts]) - counts) <= 2).all()
    assert not np.intersect1d(BURSTS[bursts], np.delete(BURSTS, bursts)).size


def test_metadata_baseline_falls_back_to_the_largest_class_for_an_unseen_session() -> None:
    predictions = predict_from_metadata(
        np.array([0, 0, 0, 1, 1, 1, 1]), np.array([2, 2, 0, 1, 1, 1, 0]), np.array([0, 1, 3])
    )
    assert predictions.tolist() == [2, 1, 1]


def test_joined_rows_return_to_the_metadata_order() -> None:
    rows = np.arange(12).reshape(6, 2)
    is_train = np.array([True, False, True, True, False, True])
    assert (in_metadata_order(rows[is_train], rows[~is_train], is_train) == rows).all()


def test_interval_of_a_known_sample() -> None:
    mean, plain, corrected = mean_interval(np.array([1.0, 2.0, 3.0]), test_to_train=0.25)
    assert mean == 2
    assert plain == pytest.approx(4.3027 / np.sqrt(3), rel=1e-4)
    assert corrected == pytest.approx(4.3027 * np.sqrt(1 / 3 + 0.25), rel=1e-4)
