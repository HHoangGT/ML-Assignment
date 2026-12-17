"""Linear probes of few_label.py on changed features: after the CLIP projection, with patch tokens, L2 normalised.

The unchanged features are the linear_probe rows of results/few_label.csv.
"""

import time
from itertools import product

import numpy as np
import yaml

from classifiers import fit_logreg, select_C
from data import load_dataset
from embeddings import load_embeddings
from metrics import score
from paths import CONFIGS
from splits import label_subset
from tables import finished, record

TABLE = "ablation"


def build_feature(part: dict[str, np.ndarray], features: list[str], l2: bool) -> np.ndarray:
    """The named features side by side, with every row scaled to length 1 if l2 is set."""
    x = np.concatenate([part[name] for name in features], axis=1)
    return x / np.linalg.norm(x, axis=1, keepdims=True) if l2 else x


def main() -> None:
    config = yaml.safe_load((CONFIGS / "ablation.yaml").read_text())
    for dataset_name in config["datasets"]:
        dataset = load_dataset(dataset_name)
        y, test_y = dataset.train.labels, dataset.test.labels
        for variant in config["variants"]:
            emb = load_embeddings(dataset_name, variant["backbone"])
            x, test_x = (build_feature(part, variant["features"], variant["l2"]) for part in (emb.train, emb.test))
            for fraction, seed in product(config["fractions"], config["seeds"]):
                run = {
                    "backbone": variant["backbone"],
                    "dataset": dataset_name,
                    "variant": variant["name"],
                    "fraction": fraction,
                    "seed": seed,
                }
                if finished(TABLE, run):
                    continue
                start = time.perf_counter()
                rows = label_subset(y, fraction, seed)
                C = select_C(x[rows], y[rows], seed, dataset.metric)
                model = fit_logreg(x[rows], y[rows], C)
                predictions = model.predict(test_x)
                values = {
                    "images": len(rows),
                    "C": C,
                    "hit_max_iter": model.hit_max_iter,
                    "metric": dataset.metric,
                    "value": score(dataset.metric, test_y, predictions),
                    "macro_f1": score("macro_f1", test_y, predictions),
                    "seconds": round(time.perf_counter() - start, 2),
                }
                record(TABLE, run, values, predictions)
                print(run | values, flush=True)


if __name__ == "__main__":
    main()
