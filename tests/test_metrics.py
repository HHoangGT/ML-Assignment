import numpy as np
import pytest

from metrics import score

# Class 0 has 3 of 4 images right, class 1 has 1 of 1, class 2 has 0 of 1.
LABELS = np.array([0, 0, 0, 0, 1, 2])
PREDICTIONS = np.array([0, 0, 0, 1, 1, 0])


@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        ("accuracy", 100 * 4 / 6),
        ("mean_per_class", 100 * (3 / 4 + 1 + 0) / 3),
        ("macro_f1", 100 * (3 / 4 + 2 / 3 + 0) / 3),
    ],
)
def test_score_matches_hand_computed_percent(metric: str, expected: float) -> None:
    assert score(metric, LABELS, PREDICTIONS) == pytest.approx(expected)
