"""Stratified index splits. Pure functions of the labels and the seed, so every model sees the same images."""

import numpy as np


def label_subset(labels: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Sorted indices of a stratified subset with at least one image per class."""
    rng = np.random.default_rng(seed)
    chosen = []
    for label in np.unique(labels):
        # The order does not depend on the fraction, so a smaller subset is a prefix of a larger one.
        order = rng.permutation(np.flatnonzero(labels == label))
        chosen.append(order[: max(1, round(fraction * len(order)))])
    return np.sort(np.concatenate(chosen))


def holdout(labels: np.ndarray, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Sorted (fit, validation) indices. A class with a single image has it in validation only."""
    validation = label_subset(labels, fraction, seed)
    return np.setdiff1d(np.arange(len(labels)), validation), validation
