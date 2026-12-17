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


if __name__ == "__main__":
    import pandas as pd

    from data import DATASETS, load_dataset
    from paths import RESULTS

    rows = []
    for name in DATASETS:
        try:
            labels = load_dataset(name).train.labels
        except FileNotFoundError as error:
            print(f"skip {name}: {error}")
            continue
        for fraction in (0.01, 0.1, 1.0):
            for seed in range(3):
                counts = np.bincount(labels[label_subset(labels, fraction, seed)])
                rows.append((name, fraction, seed, counts.sum(), counts.min(), counts.max()))
    table = pd.DataFrame(
        rows, columns=["dataset", "fraction", "seed", "images", "smallest_class", "largest_class"]
    )
    print(table.to_string(index=False))
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "label_subsets.csv", index=False)
