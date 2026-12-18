"""95% bootstrap intervals over the test images, from the stored predictions of few_label, finetune and ablation.

At 100% of the labels all seeds share the training rows, so their spread says nothing about the test set. The
intervals do not cover the choice of the labelled images. At 1% and 10% the column seed_std shows that part.
"""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from data import Dataset, load_dataset, paddy_metadata
from metrics import Metric
from paths import PREDICTIONS, RESULTS

DATASETS = ["cifar10", "cifar100", "pets", "paddy"]
NEIGHBOURS = ["dinov2_vitb14", "clip_vitb16", "sup_rn50", "simclr_rn50"]  # each is compared with the next one
RESAMPLES = 10_000
CONFUSION_OF = {"backbone": "dinov2_vitb14", "dataset": "paddy", "method": "linear_probe", "fraction": 1.0}

Cell = tuple[str, str, float]  # backbone, method, fraction


@dataclass(frozen=True)
class Scores:
    """One row per seed, for one cell or for the paired difference of two cells."""

    seeds: list[int]
    test: np.ndarray  # (seeds,), on the whole test set
    resampled: np.ndarray  # (seeds, resamples)

    def minus(self, other: "Scores") -> "Scores":
        seeds = [seed for seed in self.seeds if seed in other.seeds]
        a, b = ([scores.seeds.index(seed) for seed in seeds] for scores in (self, other))
        return Scores(seeds, self.test[a] - other.test[b], self.resampled[a] - other.resampled[b])

    def summary(self) -> dict[str, float]:
        # The seeds are averaged inside each resample, so the interval belongs to the mean of the seeds.
        low, high = np.percentile(self.resampled.mean(axis=0), [2.5, 97.5])
        seed_std = self.test.std(ddof=1) if len(self.seeds) > 1 else np.nan
        return {"seeds": len(self.seeds), "value": self.test.mean(), "low": low, "high": high, "seed_std": seed_std}


def resample(units: np.ndarray, resamples: int, seed: int) -> np.ndarray:
    """How often each resample draws each image, shape (resamples, images). Images of one unit stay together."""
    _, unit_of_image = np.unique(units, return_inverse=True)
    n = unit_of_image.max() + 1
    draws = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=resamples)
    return draws[:, unit_of_image].astype(np.float32)


def weighted_scores(metric: Metric, labels: np.ndarray, predictions: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """metrics.score for every row of predictions and every row of weights. No dataset is scored with macro F1."""
    # Accuracy is the recall of one class that holds every image.
    classes = labels if metric == "mean_per_class" else np.zeros_like(labels)
    hits = (predictions == labels).astype(np.float32)
    recalls = []
    for c in np.unique(classes):
        rows = classes == c
        recalls.append(hits[:, rows] @ weights[:, rows].T / weights[:, rows].sum(axis=1))
    return 100 * np.mean(recalls, axis=0, dtype=np.float64)


def read_runs() -> pd.DataFrame:
    """Every finished run with its stored value and the file of its predictions."""
    few_label = pd.read_csv(RESULTS / "few_label.csv").assign(table="few_label")
    ablation = pd.read_csv(RESULTS / "ablation.csv").rename(columns={"variant": "method"}).assign(table="ablation")
    runs = pd.concat([few_label, ablation])
    parts = zip(runs["backbone"], runs["dataset"], runs["method"], runs["fraction"], runs["seed"])
    runs["file"] = ["_".join(map(str, part)) for part in parts]
    finals = sorted((RESULTS / "finetune").glob("final_*.json"))
    finetune = pd.DataFrame([json.loads(path.read_text()) | {"file": path.stem} for path in finals])
    runs = pd.concat([runs, finetune.assign(table="finetune", method="finetune")])
    return runs[["table", "backbone", "dataset", "method", "fraction", "seed", "value", "file"]]


def score_cells(runs: pd.DataFrame, dataset: Dataset, weights: np.ndarray) -> dict[Cell, Scores]:
    labels = dataset.test.labels
    cells = {}
    for cell, rows in runs.groupby(["backbone", "method", "fraction"], sort=False):
        predictions = np.stack([np.load(PREDICTIONS / row.table / f"{row.file}.npy") for row in rows.itertuples()])
        test = weighted_scores(dataset.metric, labels, predictions, np.ones((1, len(labels)), np.float32))[:, 0]
        # The predictions are shared between working copies, the tables are not.
        if np.abs(test - rows["value"]).max() > 1e-3:
            raise ValueError(f"{dataset.name} {cell}: the predictions do not give the values of the table")
        cells[cell] = Scores(list(rows["seed"]), test, weighted_scores(dataset.metric, labels, predictions, weights))
    return cells


def compare(cells: dict[Cell, Scores]) -> list[dict]:
    """A row for every cell of few_label and finetune, and for every paired difference."""
    rows = []

    def add(comparison: str, cell: Cell, minus: Cell | None = None) -> None:
        if cell not in cells or (minus and minus not in cells):
            return  # not trained yet, or a backbone that has no probe
        scores = cells[cell].minus(cells[minus]) if minus else cells[cell]
        names = dict(zip(["backbone", "method", "fraction"], cell))
        minus_names = {"minus_backbone": minus[0], "minus_method": minus[1]} if minus else {}
        rows.append({"comparison": comparison} | names | minus_names | scores.summary())

    for backbone, method, fraction in cells:
        cell, probe = (backbone, method, fraction), (backbone, "linear_probe", fraction)
        if method in ("linear_probe", "knn", "finetune"):
            add("score", cell)
        if method in ("knn", "finetune"):
            add("method", cell, probe)
        elif method != "linear_probe":
            add("ablation", cell, probe)
        elif backbone in NEIGHBOURS[:-1]:
            add("backbone", cell, (NEIGHBOURS[NEIGHBOURS.index(backbone) + 1], method, fraction))
    return rows


def confusion(runs: pd.DataFrame, dataset: Dataset) -> pd.DataFrame:
    """Test images per true and predicted class, averaged over the seeds."""
    files = runs.loc[(runs[list(CONFUSION_OF)] == pd.Series(CONFUSION_OF)).all(axis=1), "file"]
    counts = np.zeros((len(dataset.classes), len(dataset.classes)))
    for file in files:
        np.add.at(counts, (dataset.test.labels, np.load(PREDICTIONS / "few_label" / f"{file}.npy")), 1 / len(files))
    true, predicted = np.indices(counts.shape).reshape(2, -1)
    names = np.array(dataset.classes)
    return pd.DataFrame({"true": names[true], "predicted": names[predicted], "images": counts.ravel().round(2)})


def main() -> None:
    runs = read_runs()
    bursts = paddy_metadata().query("split == 'test'")["group"].to_numpy()
    rows, sizes = [], []
    for name in DATASETS:
        dataset = load_dataset(name)
        images = len(dataset.test.labels)
        units = bursts if name == "paddy" else np.arange(images)
        sizes.append(
            {
                "dataset": name,
                "classes": len(dataset.classes),
                "metric": dataset.metric,
                "train_images": len(dataset.train.labels),
                "test_images": images,
                "test_units": len(np.unique(units)),
            }
        )
        cells = score_cells(runs[runs["dataset"] == name], dataset, resample(units, RESAMPLES, seed=0))
        rows += [{"dataset": name} | row for row in compare(cells)]
        if name == CONFUSION_OF["dataset"]:
            confusion(runs, dataset).to_csv(RESULTS / "paddy_confusion.csv", index=False)
        print(f"{name}: {len(cells)} cells, every stored value confirmed", flush=True)
    pd.DataFrame(sizes).to_csv(RESULTS / "datasets.csv", index=False)
    columns = ["dataset", "fraction", "comparison", "backbone", "method", "minus_backbone", "minus_method"]
    columns += ["seeds", "value", "low", "high", "seed_std"]
    pd.DataFrame(rows)[columns].round(4).to_csv(RESULTS / "intervals.csv", index=False)


if __name__ == "__main__":
    main()
