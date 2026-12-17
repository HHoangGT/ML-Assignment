"""Result tables that grow by one row per run, so an interrupted script continues where it stopped.

One process writes a table at a time.
"""

import csv

import numpy as np

from paths import PREDICTIONS, RESULTS

Run = dict[str, str | int | float]  # the columns that identify a run


def finished(table: str, run: Run) -> bool:
    path = RESULTS / f"{table}.csv"
    if not path.exists():
        return False
    with path.open(newline="") as file:
        return any(all(row[key] == str(value) for key, value in run.items()) for row in csv.DictReader(file))


def record(table: str, run: Run, values: dict[str, str | int | float], predictions: np.ndarray) -> None:
    """Store the test predictions of a run, then its row."""
    folder = PREDICTIONS / table
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / ("_".join(map(str, run.values())) + ".npy"), predictions.astype(np.int16))

    path = RESULTS / f"{table}.csv"
    path.parent.mkdir(exist_ok=True)
    columns = [*run, *values]
    is_new = not path.exists()
    if not is_new:
        with path.open(newline="") as file:
            if next(csv.reader(file)) != columns:
                raise ValueError(f"{path} has other columns than {columns}")
    with path.open("a", newline="") as file:
        writer = csv.DictWriter(file, columns)
        if is_new:
            writer.writeheader()
        writer.writerow(run | values)
