import math

import numpy as np
import pytest
import torch
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import classifiers
from classifiers import (
    CLIP_LAMBDAS,
    fit_logreg,
    knn_predict,
    search_clip,
    search_grid,
    select_C,
    select_k,
    validation_splits,
)


def blobs(n: int, dim: int, n_classes: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.permutation(np.arange(n) % n_classes)
    centres = rng.normal(size=(n_classes, dim))
    return (centres[y] + 1.5 * rng.normal(size=(n, dim))).astype(np.float32), y


@pytest.mark.parametrize("C", [1e-3, 0.316, 100])
def test_gpu_fit_equals_cpu_fit(C: float) -> None:
    x, y = blobs(1500, 20, 5)
    gpu = fit_logreg(x[:1000], y[:1000], C)
    cpu = LogisticRegression(C=C, max_iter=1000, tol=1e-4 / 1000)
    cpu.fit(x[:1000].astype(np.float64), y[:1000])
    np.testing.assert_allclose(gpu.model.coef_.cpu().numpy(), cpu.coef_, atol=1e-5)
    np.testing.assert_array_equal(gpu.predict(x[1000:]), cpu.predict(x[1000:].astype(np.float64)))


def test_fit_reports_when_the_solver_hits_max_iter(monkeypatch: pytest.MonkeyPatch) -> None:
    x, y = blobs(200, 20, 5)
    assert not fit_logreg(x, y, 1.0).hit_max_iter
    monkeypatch.setattr(classifiers, "MAX_ITER", 2)
    assert fit_logreg(x, y, 1.0).hit_max_iter


def test_fit_does_not_depend_on_the_number_of_threads() -> None:
    x, y = blobs(2000, 1024, 20)  # BLAS uses one thread for vectors below 10,000 numbers
    weights = []
    for threads in (2, 8):
        with threadpool_limits(threads):
            weights.append(fit_logreg(x, y, 1000.0).model.coef_.cpu().numpy())
    np.testing.assert_array_equal(*weights)


def record_fits(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Replace the solver. Column 0 of x must hold the row number."""
    fits: list[dict] = []

    class Fake:
        def __init__(self, x: np.ndarray, y: np.ndarray, C: float, dtype: torch.dtype) -> None:
            self.record = {"C": C, "fit": x[:, 0].astype(int)}
            fits.append(self.record)

        def predict(self, x: np.ndarray) -> np.ndarray:
            self.record["val"] = x[:, 0].astype(int)
            return np.zeros(len(x), dtype=np.int64)

    monkeypatch.setattr(classifiers, "fit_logreg", Fake)
    return fits


@pytest.mark.parametrize("peak", range(len(CLIP_LAMBDAS)))
def test_search_clip_finds_every_grid_peak_in_15_fits(
    peak: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    evaluated = []

    def smooth_score(x, y, fit, val, C, metric) -> float:
        evaluated.append(C)
        return -abs(math.log10(1 / C) - math.log10(CLIP_LAMBDAS[peak]))

    monkeypatch.setattr(classifiers, "_validation_score", smooth_score)
    best = search_clip(np.zeros((20, 1)), np.arange(20) % 2, 0, "accuracy")
    assert best == pytest.approx(1 / CLIP_LAMBDAS[peak])
    assert len(evaluated) <= 15


def test_validation_rows_are_never_fitted(monkeypatch: pytest.MonkeyPatch) -> None:
    fits = record_fits(monkeypatch)
    x, y = np.arange(100.0)[:, None], np.arange(100) % 4
    search_clip(x, y, 0, "accuracy")
    search_grid(x, y, 0, [0.1, 1.0], "accuracy")
    select_C(x, y, 0, "accuracy")
    for f in fits:
        assert sorted([*f["fit"], *f["val"]]) == list(range(100))


def test_ties_prefer_the_stronger_regularisation(monkeypatch: pytest.MonkeyPatch) -> None:
    record_fits(monkeypatch)
    x, y = np.arange(40.0)[:, None], np.arange(40) % 4
    assert search_clip(x, y, 0, "accuracy") == pytest.approx(1e-6)
    assert search_grid(x, y, 0, [1.0, 0.1, 10.0], "accuracy") == 0.1
    assert select_C(x, y, 0, "accuracy") == pytest.approx(1e-6)


def test_scores_that_differ_by_rounding_are_ties(monkeypatch: pytest.MonkeyPatch) -> None:
    def almost_equal(x, y, fit, val, C, metric) -> float:
        return 93.75375375375376 if C > 1 else 93.75375375375373

    monkeypatch.setattr(classifiers, "_validation_score", almost_equal)
    x, y = np.zeros((40, 1)), np.arange(40) % 4
    assert search_clip(x, y, 0, "accuracy") == pytest.approx(1e-6)
    assert search_grid(x, y, 0, [0.1, 10.0], "accuracy") == 0.1
    assert select_C(x, y, 0, "accuracy") == pytest.approx(1e-6)


@pytest.mark.parametrize(("smallest_class", "folds"), [(1, 0), (2, 2), (3, 3), (8, 5), (9_000, 1)])
def test_number_of_validation_splits(smallest_class: int, folds: int) -> None:
    y = np.repeat([0, 1], [smallest_class + 10, smallest_class])
    splits = validation_splits(y, 0)
    assert len(splits) == folds
    for fit, val in splits:
        assert sorted([*fit, *val]) == list(range(len(y)))
        assert set(y[fit]) == set(y[val]) == {0, 1}


def test_one_image_per_class_uses_the_fixed_hyperparameters() -> None:
    x, y = np.eye(5, dtype=np.float32), np.arange(5)
    assert select_C(x, y, 0, "accuracy") == 1.0
    assert select_k(x, y, 0, "accuracy") == 1


def test_select_k_avoids_the_nearest_neighbour_when_labels_are_noisy() -> None:
    x, y = blobs(600, 8, 3)
    noisy = np.where(np.random.default_rng(1).random(600) < 0.3, (y + 1) % 3, y)
    assert select_k(x, noisy, 0, "accuracy") > 1


def test_knn_equals_direct_implementation() -> None:
    x, y = blobs(1800, 8, 6)
    train_x, train_y, test_x = x[:300], y[:300], x[300:]
    ks = [1, 5, 20, 1000]
    predictions = knn_predict(train_x, train_y, test_x, ks, 6)
    unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)
    similarity = unit(test_x.astype(np.float64)) @ unit(train_x.astype(np.float64)).T
    order = np.argsort(-similarity, axis=1)
    for k in ks:
        for i, row in enumerate(order[:, :k]):
            votes = np.bincount(train_y[row], softmax(similarity[i, row] / 0.07), minlength=6)
            assert predictions[k][i] == votes.argmax()


def test_solver_reaches_the_optimum_of_the_summed_loss() -> None:
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(10), 1000)
    x = (rng.normal(size=(10, 64))[y] + 3 * rng.normal(size=(len(y), 64))).astype(np.float32)
    C = 1.0

    model = fit_logreg(x, y, C).model
    coef, intercept = model.coef_.cpu().numpy(), model.intercept_.cpu().numpy()
    logits = x @ coef.T + intercept
    residual = np.exp(logits - logits.max(1, keepdims=True))
    residual = residual / residual.sum(1, keepdims=True) - np.eye(10)[y]

    assert np.abs(residual.T @ x + coef / C).max() < 1e-2
