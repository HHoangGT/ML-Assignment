"""Logistic regression, regularisation search and kNN on frozen embeddings.

Every search breaks ties in favour of the stronger regularisation (smaller C) or the smaller k.
Scores are rounded first, because equal scores can differ in the last digit of a float.
"""

import os

# scikit-learn checks this on every call and refuses GPU arrays without it.
os.environ["SCIPY_ARRAY_API"] = "1"

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import sklearn
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from metrics import Metric, score
from splits import holdout

MAX_ITER = 1000  # CLIP Appendix A.3; dinov2/eval/log_regression.py
# scikit-learn 0.23 (2020) minimised the summed loss and stopped at a gradient of 1e-4. Version 1.9
# minimises the mean loss, so the same gradient is 1e-4 / n. Version 0.23 also stopped on a small change
# of the loss, which 1.9 does not, so many fits here run until MAX_ITER.
GRADIENT_TOLERANCE = 1e-4
SCORE_DIGITS = 9
HOLDOUT_FRACTION = 0.1
MAX_FOLDS = 5
MAX_ROWS_FOR_FOLDS = 10_000
FEW_LABEL_CS = np.logspace(-6, 5, 12)
FEW_LABEL_KS = (1, 5, 10, 20)
KNN_TEMPERATURE = 0.07  # dinov2/eval/knn.py
KNN_BATCH = 1024

SIMCLR_GRID = np.logspace(-6, 5, 45)  # SimCLR Appendix B.8.1; dinov2/eval/log_regression.py

STEPS_PER_DECADE = 8
CLIP_LAMBDAS = np.logspace(-6, 6, 12 * STEPS_PER_DECADE + 1)  # CLIP Appendix A.3


def _to_gpu(x: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(x, device="cuda", dtype=dtype)


@dataclass(frozen=True)
class LogReg:
    model: LogisticRegression
    hit_max_iter: bool

    def predict(self, x: np.ndarray) -> np.ndarray:
        with sklearn.config_context(array_api_dispatch=True):
            return self.model.predict(_to_gpu(x, self.model.coef_.dtype)).cpu().numpy()


def fit_logreg(x: np.ndarray, y: np.ndarray, C: float, dtype: torch.dtype = torch.float64) -> LogReg:
    # L-BFGS itself runs on the CPU, and its sums depend on the number of threads.
    with sklearn.config_context(array_api_dispatch=True), threadpool_limits(1):
        model = LogisticRegression(C=C, max_iter=MAX_ITER, tol=GRADIENT_TOLERANCE / len(x))
        model.fit(_to_gpu(x, dtype), torch.tensor(y, device="cuda"))
    return LogReg(model, hit_max_iter=int(model.n_iter_.max()) >= MAX_ITER)


def _validation_score(
    x: np.ndarray, y: np.ndarray, fit: np.ndarray, val: np.ndarray, C: float, metric: Metric
) -> float:
    # float32 is 5 to 17 times faster on the GPU. Near the best C of CLIP ViT-B/16 on CIFAR-100 the
    # validation accuracy differs by 0.02 to 0.04 points. The model that is reported uses float64.
    return score(metric, y[val], fit_logreg(x[fit], y[fit], C, torch.float32).predict(x[val]))


def _best_C(evaluate: Callable[[float], float], grid: Iterable[float]) -> float:
    # max keeps the first of equal values, hence the ascending order.
    return float(max(sorted(grid), key=lambda C: round(evaluate(C), SCORE_DIGITS)))


def _binary_search(evaluate: Callable[[float], float]) -> float:
    """Return the best lambda of CLIP_LAMBDAS, assuming a single peak."""
    scores: dict[int, float] = {}
    step = 2 * STEPS_PER_DECADE
    candidates = range(0, len(CLIP_LAMBDAS), step)
    while True:
        for i in candidates:
            if i not in scores and 0 <= i < len(CLIP_LAMBDAS):
                scores[i] = round(evaluate(CLIP_LAMBDAS[i]), SCORE_DIGITS)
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


def validation_splits(y: np.ndarray, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """(fit, validation) rows inside a labelled subset. Empty when a class has a single image.

    Stratified folds, as many as the smallest class has images, at most 5. Larger subsets use one
    10% holdout, like the papers.
    """
    smallest_class = np.unique(y, return_counts=True)[1].min()
    if smallest_class < 2:
        return []
    if len(y) > MAX_ROWS_FOR_FOLDS:
        return [holdout(y, HOLDOUT_FRACTION, seed)]
    folds = StratifiedKFold(min(smallest_class, MAX_FOLDS), shuffle=True, random_state=seed)
    return list(folds.split(y, y))


def select_C(x: np.ndarray, y: np.ndarray, seed: int, metric: Metric) -> float:
    """C of FEW_LABEL_CS with the best mean validation score, or 1 when no validation is possible."""
    splits = validation_splits(y, seed)
    if not splits:
        return 1.0
    return _best_C(
        lambda C: np.mean([_validation_score(x, y, fit, val, C, metric) for fit, val in splits]),
        FEW_LABEL_CS,
    )


def select_k(x: np.ndarray, y: np.ndarray, seed: int, metric: Metric) -> int:
    """k of FEW_LABEL_KS with the best mean validation score, or 1 when no validation is possible."""
    splits = validation_splits(y, seed)
    if not splits:
        return 1
    scores: dict[int, list[float]] = {k: [] for k in FEW_LABEL_KS}
    for fit, val in splits:
        for k, predictions in knn_predict(x[fit], y[fit], x[val], FEW_LABEL_KS, y.max() + 1).items():
            scores[k].append(score(metric, y[val], predictions))
    return max(FEW_LABEL_KS, key=lambda k: round(np.mean(scores[k]), SCORE_DIGITS))


def knn_predict(
    train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, ks: Sequence[int], n_classes: int
) -> dict[int, np.ndarray]:
    """Weighted kNN of dinov2/eval/knn.py. A k above the number of training rows uses them all."""
    train = F.normalize(torch.tensor(train_x, device="cuda"), dim=1)
    labels = torch.tensor(train_y, device="cuda")
    max_k = min(max(ks), len(train))
    predictions: dict[int, list[torch.Tensor]] = {k: [] for k in ks}
    for batch in torch.tensor(test_x).split(KNN_BATCH):
        similarity, neighbours = (F.normalize(batch.cuda(), dim=1) @ train.T).topk(max_k)
        weights = (similarity / KNN_TEMPERATURE).softmax(dim=1)
        for k in ks:
            votes = torch.zeros(len(batch), n_classes, device="cuda")
            votes.scatter_add_(1, labels[neighbours[:, :k]], weights[:, :k])
            predictions[k].append(votes.argmax(dim=1))
    return {k: torch.cat(p).cpu().numpy() for k, p in predictions.items()}
