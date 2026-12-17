from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import few_label
import tables
from data import Dataset, ImageSet
from embeddings import Embeddings
from splits import label_subset

CONFIG = """
datasets: [toy]
backbones: {model: feature}
methods: [linear_probe, knn]
fractions: [0.1]
seeds: [0]
"""


def test_a_run_uses_only_the_labelled_subset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(0)
    y, test_y = np.arange(400) % 4, np.arange(80) % 4
    centres = 3 * rng.normal(size=(4, 8))
    x, test_x = ((centres[labels] + rng.normal(size=(len(labels), 8))).astype(np.float32) for labels in (y, test_y))
    # scikit-learn rejects NaN, and a NaN neighbour wins every vote.
    x[np.setdiff1d(np.arange(400), label_subset(y, 0.1, 0))] = np.nan

    dataset = Dataset("toy", tuple("abcd"), "accuracy", ImageSet([], y), ImageSet([], test_y))
    (tmp_path / "few_label.yaml").write_text(CONFIG)
    monkeypatch.setattr(few_label, "CONFIGS", tmp_path)
    monkeypatch.setattr(few_label, "load_dataset", lambda name: dataset)
    monkeypatch.setattr(few_label, "load_embeddings", lambda *_: Embeddings({"feature": x}, {"feature": test_x}))
    monkeypatch.setattr(tables, "RESULTS", tmp_path)
    monkeypatch.setattr(tables, "PREDICTIONS", tmp_path / "predictions")

    few_label.main()
    few_label.main()  # a second start adds no rows

    table = pd.read_csv(tmp_path / "few_label.csv")
    assert table["method"].tolist() == ["linear_probe", "knn"]
    assert table["images"].tolist() == [40, 40]
    assert table["feature"].tolist() == ["feature", "feature"]
    assert (table["value"] > 80).all()
    for method, value in zip(table["method"], table["value"]):
        predictions = np.load(tmp_path / "predictions" / "few_label" / f"model_toy_{method}_0.1_0.npy")
        assert value == pytest.approx(100 * np.mean(predictions == test_y))
