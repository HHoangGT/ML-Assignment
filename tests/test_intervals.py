import numpy as np
import pytest

from intervals import Scores, resample, weighted_scores
from metrics import score


def test_a_burst_is_drawn_as_a_whole() -> None:
    # 20 bursts of 5 images. The classifier is right on all images of a burst or on none.
    bursts = np.repeat(np.arange(20), 5)
    labels = np.zeros(100, dtype=int)
    predictions = (bursts % 2)[None]

    weights = resample(bursts, 4000, seed=0)
    assert (weights.reshape(4000, 20, 5) == weights[:, ::5, None]).all()
    assert (weights.sum(axis=1) == 100).all()

    # The standard error of a mean of 20 independent values, not of 100.
    by_burst = weighted_scores("accuracy", labels, predictions, weights)
    by_image = weighted_scores("accuracy", labels, predictions, resample(np.arange(100), 4000, seed=0))
    assert by_burst.std() == pytest.approx(100 * np.sqrt(0.25 / 20), rel=0.05)
    assert by_image.std() == pytest.approx(100 * np.sqrt(0.25 / 100), rel=0.05)


def test_a_paired_difference_uses_the_same_resamples_and_seeds() -> None:
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 3, 300)
    weights = resample(np.arange(300), 500, seed=0)
    a = np.where(rng.random((2, 300)) < 0.6, labels, (labels + 1) % 3)
    b = a[[0]].copy()
    wrong = np.flatnonzero(b[0] != labels)[:30]
    b[0, wrong] = labels[wrong]  # b is right on 30 images more and equal to seed 0 of a elsewhere

    def scores(predictions: np.ndarray) -> Scores:
        test = np.array([score("mean_per_class", labels, row) for row in predictions])
        return Scores([0, 1][: len(predictions)], test, weighted_scores("mean_per_class", labels, predictions, weights))

    better, same = scores(b).minus(scores(a)), scores(b).minus(scores(b))
    assert better.seeds == [0]
    assert (better.resampled >= 0).all()  # unpaired resamples would give negative differences too
    assert better.summary()["low"] < better.test[0] < better.summary()["high"]
    assert (same.resampled == 0).all()


def test_weighted_scores_equal_the_metrics_on_the_drawn_images() -> None:
    rng = np.random.default_rng(1)
    labels, predictions = rng.integers(0, 4, (2, 200))
    weights = resample(np.arange(200), 3, seed=0)
    for metric in ("accuracy", "mean_per_class"):
        expected = [score(metric, np.repeat(labels, w), np.repeat(predictions, w)) for w in weights.astype(int)]
        assert weighted_scores(metric, labels, predictions[None], weights)[0] == pytest.approx(expected, rel=1e-5)
