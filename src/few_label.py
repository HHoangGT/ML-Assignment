"""Linear probe and kNN on frozen features, trained on 1%, 10% and 100% of the labels."""

import time
from itertools import product

import numpy as np
import yaml

from classifiers import fit_logreg, knn_predict, select_C, select_k
from data import load_dataset
from embeddings import load_embeddings
from metrics import Metric, score
from paths import CONFIGS
from splits import label_subset
from tables import finished, record

TABLE = "few_label"


def classify(
    method: str, x: np.ndarray, y: np.ndarray, test_x: np.ndarray, seed: int, metric: Metric
) -> tuple[float, bool | str, np.ndarray]:
    """(C or k, hit_max_iter, test predictions). x and y are the labelled subset and nothing else."""
    if method == "linear_probe":
        C = select_C(x, y, seed, metric)
        model = fit_logreg(x, y, C)
        return C, model.hit_max_iter, model.predict(test_x)
    if method == "knn":
        k = select_k(x, y, seed, metric)
        return k, "", knn_predict(x, y, test_x, [k], y.max() + 1)[k]
    raise ValueError(f"unknown method: {method}")


def main() -> None:
    config = yaml.safe_load((CONFIGS / "few_label.yaml").read_text())
    for dataset_name in config["datasets"]:
        dataset = load_dataset(dataset_name)
        y, test_y = dataset.train.labels, dataset.test.labels
        for backbone, feature in config["backbones"].items():
            emb = load_embeddings(dataset_name, backbone)
            x, test_x = emb.train[feature], emb.test[feature]
            for method, fraction, seed in product(config["methods"], config["fractions"], config["seeds"]):
                run = {
                    "backbone": backbone,
                    "dataset": dataset_name,
                    "method": method,
                    "fraction": fraction,
                    "seed": seed,
                }
                if finished(TABLE, run):
                    continue
                start = time.perf_counter()
                rows = label_subset(y, fraction, seed)
                hyperparameter, hit_max_iter, predictions = classify(
                    method, x[rows], y[rows], test_x, seed, dataset.metric
                )
                values = {
                    "feature": feature,
                    "images": len(rows),
                    "hyperparameter": hyperparameter,
                    "hit_max_iter": hit_max_iter,
                    "metric": dataset.metric,
                    "value": score(dataset.metric, test_y, predictions),
                    "macro_f1": score("macro_f1", test_y, predictions),
                    "seconds": round(time.perf_counter() - start, 2),
                }
                record(TABLE, run, values, predictions)
                print(run | values, flush=True)


if __name__ == "__main__":
    main()
