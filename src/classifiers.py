"""Logistic regression and regularisation search on frozen embeddings.

Every search breaks ties in favour of the stronger regularisation (smaller C).
"""

import os

# scipy reads this once, at import time; sklearn refuses GPU arrays without it.
os.environ["SCIPY_ARRAY_API"] = "1"

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import sklearn
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from metrics import Metric, score
from splits import holdout

MAX_ITER = 1000  # CLIP Appendix A.3; dinov2/eval/log_regression.py
HOLDOUT_FRACTION = 0.1
MAX_FOLDS = 5

SIMCLR_GRID = np.logspace(-6, 5, 45)  # SimCLR Appendix B.8.1; dinov2/eval/log_regression.py

STEPS_PER_DECADE = 8
CLIP_LAMBDAS = np.logspace(-6, 6, 12 * STEPS_PER_DECADE + 1)  # CLIP Appendix A.3


def _to_gpu(x: np.ndarray) -> torch.Tensor:
    return torch.tensor(x, device="cuda", dtype=torch.float64)


@dataclass(frozen=True)
class LogReg:
    model: LogisticRegression
    hit_max_iter: bool

    def predict(self, x: np.ndarray) -> np.ndarray:
        with sklearn.config_context(array_api_dispatch=True):
            return self.model.predict(_to_gpu(x)).cpu().numpy()


def fit_logreg(x: np.ndarray, y: np.ndarray, C: float) -> LogReg:
    with sklearn.config_context(array_api_dispatch=True):
        model = LogisticRegression(C=C, max_iter=MAX_ITER)
        model.fit(_to_gpu(x), torch.tensor(y, device="cuda"))
    return LogReg(model, hit_max_iter=int(model.n_iter_.max()) >= MAX_ITER)


def _validation_score(
    x: np.ndarray, y: np.ndarray, fit: np.ndarray, val: np.ndarray, C: float, metric: Metric
) -> float:
    return score(metric, y[val], fit_logreg(x[fit], y[fit], C).predict(x[val]))


def _best_C(evaluate: Callable[[float], float], grid: Iterable[float]) -> float:
    # max keeps the first of equal values, hence the ascending order.
    return float(max(sorted(grid), key=evaluate))


def _binary_search(evaluate: Callable[[float], float]) -> float:
    """Return the best lambda of CLIP_LAMBDAS, assuming a single peak."""
    scores: dict[int, float] = {}
    step = 2 * STEPS_PER_DECADE
    candidates = range(0, len(CLIP_LAMBDAS), step)
    while True:
        for i in candidates:
            if i not in scores and 0 <= i < len(CLIP_LAMBDAS):
                scores[i] = evaluate(CLIP_LAMBDAS[i])
        peak = max(scores, key=lambda i: (scores[i], i))
        if step == 1:
            return float(CLIP_LAMBDAS[peak])
        step //= 2
        candidates = (peak - step, peak + step)


def search_clip(x: np.ndarray, y: np.ndarray, seed: int, metric: Metric) -> float:
    """Best C under the CLIP protocol (Appendix A.3), with C = 1 / lambda."""
    fit, val = holdout(y, HOLDOUT_FRACTION, seed)
    return 1 / _binary_search(lambda lam: _validation_score(x, y, fit, val, 1 / lam, metric))


def search_grid(
    x: np.ndarray, y: np.ndarray, seed: int, grid: Sequence[float], metric: Metric
) -> float:
    """Best C of the grid on a 10% holdout (SimCLR and DINOv2 use SIMCLR_GRID)."""
    fit, val = holdout(y, HOLDOUT_FRACTION, seed)
    return _best_C(lambda C: _validation_score(x, y, fit, val, C, metric), grid)


def cross_validate(
    x: np.ndarray, y: np.ndarray, seed: int, grid: Sequence[float], metric: Metric
) -> float:
    """Best C by mean validation score over stratified folds; on a tie, the smallest C.

    The number of folds is the size of the smallest class, limited to 2..5. With one
    image in every class no split exists and scikit-learn raises ValueError.
    """
    n_splits = int(np.clip(np.unique(y, return_counts=True)[1].min(), 2, MAX_FOLDS))
    folds = list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(x, y))
    return _best_C(
        lambda C: np.mean([_validation_score(x, y, fit, val, C, metric) for fit, val in folds]),
        grid,
    )
