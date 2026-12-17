from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import tables


def test_a_recorded_run_is_finished_and_the_others_are_not(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tables, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(tables, "PREDICTIONS", tmp_path / "predictions")
    runs = [{"backbone": "a", "fraction": fraction, "seed": seed} for fraction in (0.01, 1.0) for seed in (0, 1)]

    for i, run in enumerate(runs):
        assert not tables.finished("t", run)
        tables.record("t", run, {"value": 90.5 + i}, np.array([i, 99]))
        assert tables.finished("t", run)

    table = pd.read_csv(tmp_path / "results" / "t.csv")
    assert table["value"].tolist() == [90.5, 91.5, 92.5, 93.5]
    assert np.load(tmp_path / "predictions" / "t" / "a_0.01_1.npy").tolist() == [1, 99]


def test_a_row_with_other_columns_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tables, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(tables, "PREDICTIONS", tmp_path / "predictions")
    tables.record("t", {"seed": 0}, {"C": 1.0}, np.zeros(1))
    with pytest.raises(ValueError, match="other columns"):
        tables.record("t", {"seed": 1}, {"k": 5}, np.zeros(1))
