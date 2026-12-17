import numpy as np
import pytest

from splits import holdout, label_subset

# Unequal classes in shuffled order: 500, 93 and 20 images.
LABELS = np.random.default_rng(0).permutation(np.repeat([0, 1, 2], [500, 93, 20]))


@pytest.mark.parametrize(
    ("fraction", "counts"), [(0.01, [5, 1, 1]), (0.1, [50, 9, 2]), (1.0, [500, 93, 20])]
)
def test_subset_keeps_class_proportions(fraction: float, counts: list[int]) -> None:
    subset = label_subset(LABELS, fraction, seed=0)
    assert np.bincount(LABELS[subset]).tolist() == counts
    assert (np.diff(subset) > 0).all()


def test_small_subset_is_inside_large_subset() -> None:
    for seed in range(3):
        assert set(label_subset(LABELS, 0.01, seed)) <= set(label_subset(LABELS, 0.1, seed))


def test_subset_depends_only_on_the_seed() -> None:
    assert np.array_equal(label_subset(LABELS, 0.1, 1), label_subset(LABELS, 0.1, 1))
    assert not np.array_equal(label_subset(LABELS, 0.1, 1), label_subset(LABELS, 0.1, 2))


def test_holdout_is_a_stratified_partition() -> None:
    fit, validation = holdout(LABELS, 0.2, seed=0)
    assert np.array_equal(np.sort(np.concatenate([fit, validation])), np.arange(len(LABELS)))
    assert np.bincount(LABELS[validation]).tolist() == [100, 19, 4]
