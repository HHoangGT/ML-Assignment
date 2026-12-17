"""Reproduce the published linear-probe numbers with the protocol of each paper."""

import time

import pandas as pd
import yaml

import tables
from classifiers import SIMCLR_GRID, fit_logreg, search_clip, search_grid
from data import load_dataset
from embeddings import load_embeddings
from metrics import score
from paths import CONFIGS

TABLE = "reproduction"


def reproduce(probe: dict, dataset_name: str, seeds: list[int]) -> None:
    """Choose C on a holdout of the training rows, refit on all of them and score the test rows once."""
    identity = {key: probe[key] for key in ("source", "backbone")}
    identity |= {"dataset": dataset_name, "feature": probe["feature"], "protocol": probe["protocol"]}
    runs = [identity | {"seed": seed} for seed in seeds]
    missing = [run for run in runs if not tables.finished(TABLE, run)]
    if not missing:
        return

    dataset = load_dataset(dataset_name)
    emb = load_embeddings(dataset_name, probe["backbone"])
    x, y = emb.train[probe["feature"]], dataset.train.labels
    paper = probe["paper"][dataset_name]
    for run in missing:
        start = time.perf_counter()
        if probe["protocol"] == "clip":
            C = search_clip(x, y, run["seed"], dataset.metric)
        else:
            C = search_grid(x, y, run["seed"], SIMCLR_GRID, dataset.metric)
        model = fit_logreg(x, y, C)
        seconds = time.perf_counter() - start

        predictions = model.predict(emb.test[probe["feature"]])
        value = score(dataset.metric, dataset.test.labels, predictions)
        values = {
            "C": C,
            "hit_max_iter": model.hit_max_iter,
            "metric": dataset.metric,
            "value": round(value, 4),
            "paper": paper,
            "difference": round(value - paper, 4),
            "seconds": round(seconds, 1),
        }
        tables.record(TABLE, run, values, predictions)
        print(run | values, flush=True)


def summarise() -> None:
    table = pd.read_csv(tables.RESULTS / f"{TABLE}.csv")
    keys = ["source", "backbone", "dataset", "feature", "protocol", "metric", "paper"]
    summary = table.groupby(keys, sort=False)["value"].agg(["mean", "std"]).reset_index()
    summary["difference"] = summary["mean"] - summary["paper"]
    summary["within_1_point"] = summary["difference"].abs() <= 1
    columns = [*keys[:-1], "mean", "std", "paper", "difference", "within_1_point"]
    summary[columns].round(4).to_csv(tables.RESULTS / f"{TABLE}_summary.csv", index=False)


def main() -> None:
    config = yaml.safe_load((CONFIGS / "reproduce.yaml").read_text())
    for probe in config["probes"]:
        for dataset_name in probe["paper"]:
            reproduce(probe, dataset_name, config["seeds"])
    summarise()


if __name__ == "__main__":
    main()
