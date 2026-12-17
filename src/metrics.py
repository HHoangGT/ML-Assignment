"""Scores of the classifiers, in percent."""

from typing import Literal

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score

Metric = Literal["accuracy", "mean_per_class", "macro_f1"]


def score(metric: Metric, labels: np.ndarray, predictions: np.ndarray) -> float:
    if metric == "accuracy":
        value = accuracy_score(labels, predictions)
    elif metric == "mean_per_class":
        value = recall_score(labels, predictions, labels=np.unique(labels), average="macro")
    elif metric == "macro_f1":
        value = f1_score(labels, predictions, average="macro")
    else:
        raise ValueError(f"unknown metric: {metric}")
    return 100 * float(value)
