from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import reproduce
import tables
from data import Dataset, ImageSet
from embeddings import Embeddings


@pytest.fixture(autouse=True)
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(tables, "RESULTS", tmp_path)
    monkeypatch.setattr(tables, "PREDICTIONS", tmp_path / "predictions")
    return tmp_path


@pytest.mark.parametrize("protocol", ["clip", "simclr"])
def test_C_comes_from_the_training_rows_and_the_final_fit_uses_all_of_them(
    protocol: str, folders: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One-hot features: the training rows say class = column, the test labels are shifted by one.
    train_y, test_y = np.arange(60) % 3, np.arange(30) % 3
    one_hot = np.eye(3, dtype=np.float32)
    dataset = Dataset("toy", ("a", "b", "c"), "accuracy", ImageSet([], train_y), ImageSet([], (test_y + 1) % 3))
    monkeypatch.setattr(reproduce, "load_dataset", lambda name: dataset)
    emb = Embeddings({"f": one_hot[train_y]}, {"f": one_hot[test_y]})
    monkeypatch.setattr(reproduce, "load_embeddings", lambda *names: emb)
    searches, fits = [], []

    def search(name: str):
        def fake(x, y, seed, *rest) -> float:
            searches.append((name, seed, len(x)))
            return 10.0

        return fake

    original_fit = reproduce.fit_logreg
    monkeypatch.setattr(reproduce, "search_clip", search("clip"))
    monkeypatch.setattr(reproduce, "search_grid", search("simclr"))
    monkeypatch.setattr(reproduce, "fit_logreg", lambda x, y, C: fits.append((len(x), C)) or original_fit(x, y, C))

    probe = {"source": "s", "backbone": "b", "feature": "f", "protocol": protocol, "paper": {"toy": 40.0}}
    for _ in range(2):  # the second call finds both rows and fits nothing
        reproduce.reproduce(probe, "toy", [0, 1])

    assert searches == [(protocol, 0, 60), (protocol, 1, 60)]
    assert fits == [(60, 10.0), (60, 10.0)]
    table = pd.read_csv(folders / "reproduction.csv")
    assert table["value"].tolist() == [0, 0]
    assert table["difference"].tolist() == [-40, -40]


def test_summary_keeps_the_two_sources_of_one_backbone_apart(folders: Path) -> None:
    rows = [("clip", 70.0, 70.5), ("clip", 72.0, 70.5), ("simclr", 60.0, 62.5), ("simclr", 61.0, 62.5)]
    for seed, (source, value, paper) in enumerate(rows):
        run = {"source": source, "backbone": "b", "dataset": "d", "feature": "f", "protocol": "p", "seed": seed}
        tables.record("reproduction", run, {"metric": "accuracy", "value": value, "paper": paper}, np.zeros(1))
    reproduce.summarise()
    summary = pd.read_csv(folders / "reproduction_summary.csv")
    assert summary["mean"].tolist() == [71.0, 60.5]
    assert summary["std"].tolist() == pytest.approx([2**0.5, 0.5**0.5], abs=1e-4)
    assert summary["difference"].tolist() == [0.5, -2.0]
    assert summary["within_1_point"].tolist() == [True, False]
