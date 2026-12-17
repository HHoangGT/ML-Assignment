from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ablation
import tables
from data import Dataset, ImageSet
from embeddings import Embeddings
from splits import label_subset

CONFIG = """
datasets: [toy]
variants:
  - {name: joined, backbone: model, features: [a, b], l2: false}
  - {name: l2, backbone: model, features: [a], l2: true}
fractions: [0.1]
seeds: [0]
"""


def test_build_feature_joins_the_named_features_and_scales_rows() -> None:
    part = {"a": np.array([[3.0], [0.0]]), "b": np.array([[4.0], [2.0]]), "c": np.full((2, 1), 9.0)}
    assert ablation.build_feature(part, ["a", "b"], l2=False).tolist() == [[3, 4], [0, 2]]
    assert ablation.build_feature(part, ["a", "b"], l2=True) == pytest.approx(np.array([[0.6, 0.8], [0, 1]]))


def test_a_run_uses_only_the_labelled_subset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(0)
    y, test_y = np.arange(400) % 4, np.arange(80) % 4
    centres = 3 * rng.normal(size=(4, 8))
    x, test_x = ((centres[labels] + rng.normal(size=(len(labels), 8))).astype(np.float32) for labels in (y, test_y))
    # scikit-learn rejects NaN.
    x[np.setdiff1d(np.arange(400), label_subset(y, 0.1, 0))] = np.nan

    dataset = Dataset("toy", tuple("abcd"), "accuracy", ImageSet([], y), ImageSet([], test_y))
    (tmp_path / "ablation.yaml").write_text(CONFIG)
    monkeypatch.setattr(ablation, "CONFIGS", tmp_path)
    monkeypatch.setattr(ablation, "load_dataset", lambda name: dataset)
    monkeypatch.setattr(
        ablation, "load_embeddings", lambda *_: Embeddings({"a": x, "b": x}, {"a": test_x, "b": test_x})
    )
    monkeypatch.setattr(tables, "RESULTS", tmp_path)
    monkeypatch.setattr(tables, "PREDICTIONS", tmp_path / "predictions")

    ablation.main()
    ablation.main()  # a second start adds no rows

    table = pd.read_csv(tmp_path / "ablation.csv")
    assert table["variant"].tolist() == ["joined", "l2"]
    assert table["images"].tolist() == [40, 40]
    assert (table["value"] > 80).all()
