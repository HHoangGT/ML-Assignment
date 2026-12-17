"""The same probe on Paddy Doctor when images, bursts or whole capture sessions are held out.

A session is a pair of variety and age. For each seed the sessions are drawn first. The image and
burst arms then hold out as many images of each class, so the arms share class counts and sizes.
"""

import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import t as student_t
from sklearn.model_selection import StratifiedGroupKFold

from classifiers import FEW_LABEL_CS, fit_logreg, select_C
from data import load_dataset, paddy_metadata
from embeddings import load_embeddings
from metrics import score
from paths import CONFIGS, RESULTS
from splits import holdout
from tables import Run, finished, record

TABLE = "group_split"


def hold_out_sessions(
    labels: np.ndarray,
    sessions: np.ndarray,
    fraction: float,
    tolerance: float,
    class_share: tuple[float, float],
    seed: int,
) -> np.ndarray:
    """Test rows of the first random set of sessions with a valid size and a valid part of every class."""
    rng = np.random.default_rng(seed)
    images = pd.crosstab(sessions, labels).to_numpy()
    while True:
        chosen = rng.random(len(images)) < fraction
        share = images[chosen].sum(axis=0) / images.sum(axis=0)
        size = images[chosen].sum() / images.sum()
        if abs(size - fraction) <= tolerance and class_share[0] <= share.min() and share.max() <= class_share[1]:
            return np.flatnonzero(chosen[sessions])


def hold_out_images(labels: np.ndarray, counts: np.ndarray, seed: int) -> np.ndarray:
    """counts[c] random test rows of every class c."""
    rng = np.random.default_rng(seed)
    rows = [rng.choice(np.flatnonzero(labels == c), n, replace=False) for c, n in enumerate(counts)]
    return np.sort(np.concatenate(rows))


def hold_out_bursts(labels: np.ndarray, groups: np.ndarray, counts: np.ndarray, seed: int) -> np.ndarray:
    """Test rows of whole groups in random order. A group that would exceed the count of a class is skipped."""
    images = pd.crosstab(groups, labels).to_numpy()
    left = counts.copy()
    chosen = np.zeros(len(images), dtype=bool)
    for group in np.random.default_rng(seed).permutation(len(images)):
        if (images[group] <= left).all():
            chosen[group] = True
            left -= images[group]
    return np.flatnonzero(chosen[groups])


def predict_from_metadata(train_sessions: np.ndarray, train_y: np.ndarray, test_sessions: np.ndarray) -> np.ndarray:
    """Most frequent training class of the session, or of the whole training part for an unseen session."""
    images = np.zeros((max(train_sessions.max(), test_sessions.max()) + 1, train_y.max() + 1), dtype=int)
    np.add.at(images, (train_sessions, train_y), 1)
    seen = images.any(axis=1)
    return np.where(seen[test_sessions], images.argmax(axis=1)[test_sessions], images.sum(axis=0).argmax())


def select_C_by_session(x: np.ndarray, y: np.ndarray, sessions: np.ndarray, seed: int) -> float:
    """select_C with whole sessions as folds. The folds are scored together, as some miss a class."""
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(x, y, sessions))

    def validation_f1(C: float) -> float:
        predictions = np.empty_like(y)
        for fit, val in folds:
            predictions[val] = fit_logreg(x[fit], y[fit], C, torch.float32).predict(x[val])
        return score("macro_f1", y, predictions)

    return float(max(FEW_LABEL_CS, key=validation_f1))


def in_metadata_order(train: np.ndarray, test: np.ndarray, is_train: np.ndarray) -> np.ndarray:
    joined = np.empty((len(is_train), *train.shape[1:]), dtype=train.dtype)
    joined[is_train] = train
    joined[~is_train] = test
    return joined


def mean_interval(differences: np.ndarray, test_to_train: float) -> tuple[float, float, float]:
    """Mean, and half widths of the 95% t interval: plain, and corrected for the rows the splits share.

    The correction is the one of Nadeau and Bengio (2003) for repeated random splits.
    """
    n = len(differences)
    half_width = student_t.ppf(0.975, n - 1) * differences.std(ddof=1)
    return differences.mean(), half_width * np.sqrt(1 / n), half_width * np.sqrt(1 / n + test_to_train)


def summarise() -> pd.DataFrame:
    """Paired differences between two arms, and between two backbones inside one arm."""
    table = pd.read_csv(RESULTS / f"{TABLE}.csv")
    test_to_train = (table["test_images"] / table["train_images"]).mean()
    rows = []
    for metric in ("macro_f1", "accuracy", "recall_in_held_out_sessions"):
        values = table.pivot(index="seed", columns=["arm", "backbone"], values=metric)
        backbones = table["backbone"].unique()
        pairs = [
            (f"{a} - {b}", backbone, (a, backbone), (b, backbone))
            for a, b in (
                ("image_plain", "image"),
                ("image", "burst"),
                ("burst", "session"),
                ("image", "session"),
                ("session", "session_tuned_by_session"),
            )
            for backbone in backbones
            if (b, backbone) in values
        ]
        probes = [b for b in backbones if b != "metadata"]
        pairs += [
            (arm, f"{a} - {b}", (arm, a), (arm, b))
            for arm in table["arm"].unique()
            for i, a in enumerate(probes)
            for b in probes[i + 1 :]
        ]
        for arm, backbone, a, b in pairs:
            mean, plain, corrected = mean_interval((values[a] - values[b]).to_numpy(), test_to_train)
            rows.append((metric, arm, backbone, mean, plain, corrected))
    columns = ["metric", "arm", "backbone", "difference", "ci95_plain", "ci95_corrected"]
    return pd.DataFrame(rows, columns=columns).round(2)


def probe(
    x: np.ndarray, y: np.ndarray, sessions: np.ndarray, train: np.ndarray, test: np.ndarray, arm: str, seed: int
) -> tuple[float, bool, np.ndarray, float]:
    """(C, hit_max_iter, test predictions, seconds). C is chosen on the training rows."""
    start = time.perf_counter()
    if arm == "session_tuned_by_session":
        C = select_C_by_session(x[train], y[train], sessions[train], seed)
    else:
        C = select_C(x[train], y[train], seed, "macro_f1")
    model = fit_logreg(x[train], y[train], C)
    return C, model.hit_max_iter, model.predict(x[test]), time.perf_counter() - start


def main() -> None:
    config = yaml.safe_load((CONFIGS / "group_split.yaml").read_text())
    table = paddy_metadata()
    is_train = (table["split"] == "train").to_numpy()
    groups = table["group"].to_numpy()
    sessions = table.groupby(["variety", "age"]).ngroup().to_numpy()
    dataset = load_dataset("paddy")
    y = in_metadata_order(dataset.train.labels, dataset.test.labels, is_train)
    if not (np.array(dataset.classes)[y] == table["label"].str.replace("_", " ")).all():
        raise ValueError("the stored train and test rows do not follow paddy_metadata()")
    features = {}
    for backbone, feature in config["backbones"].items():
        emb = load_embeddings("paddy", backbone)
        features[backbone] = in_metadata_order(emb.train[feature], emb.test[feature], is_train)

    def store(
        run: Run, test: np.ndarray, C: float | str, hit_max_iter: bool | str, predictions: np.ndarray, seconds: float
    ) -> None:
        shared = np.isin(sessions[test], held_out_sessions[run["seed"]])
        values = {
            "train_images": len(y) - len(test),
            "test_images": len(test),
            "C": C,
            "hit_max_iter": hit_max_iter,
            "accuracy": score("accuracy", y[test], predictions),
            "macro_f1": score("macro_f1", y[test], predictions),
            "recall_in_held_out_sessions": score("mean_per_class", y[test][shared], predictions[shared]),
            "seconds": round(seconds, 2),
        }
        record(TABLE, run, values, predictions)
        print(run | values, flush=True)

    held_out_sessions = {}
    composition = []
    pending = []
    # The probes run side by side, and this process alone writes the table.
    with ProcessPoolExecutor(config["processes"], mp_context=get_context("spawn")) as pool:
        for seed in config["seeds"]:
            session_test = hold_out_sessions(
                y, sessions, config["test_fraction"], config["test_fraction_tolerance"], config["class_share"], seed
            )
            held_out_sessions[seed] = np.unique(sessions[session_test])
            counts = np.bincount(y[session_test])
            test_parts = {
                "image_plain": holdout(y, config["test_fraction"], seed)[1],
                "image": hold_out_images(y, counts, seed),
                "burst": hold_out_bursts(y, groups, counts, seed),
                "session": session_test,
                "session_tuned_by_session": session_test,
            }
            for arm, test in test_parts.items():
                train = np.setdiff1d(np.arange(len(y)), test)
                for c, name in enumerate(dataset.classes):
                    rows = test[y[test] == c]
                    composition.append(
                        {
                            "arm": arm,
                            "seed": seed,
                            "class": name,
                            "train_images": (y[train] == c).sum(),
                            "test_images": len(rows),
                            "test_sessions": len(np.unique(sessions[rows])),
                            "test_images_with_burst_in_train": np.isin(groups[rows], groups[train]).sum(),
                            "test_images_in_held_out_sessions": np.isin(sessions[rows], held_out_sessions[seed]).sum(),
                        }
                    )
                run = {"backbone": "metadata", "arm": arm, "seed": seed}
                if arm != "session_tuned_by_session" and not finished(TABLE, run):
                    store(run, test, "", "", predict_from_metadata(sessions[train], y[train], sessions[test]), 0)
                for backbone, x in features.items():
                    run = {"backbone": backbone, "arm": arm, "seed": seed}
                    if not finished(TABLE, run):
                        pending.append((run, test, pool.submit(probe, x, y, sessions, train, test, arm, seed)))
        pd.DataFrame(composition).to_csv(RESULTS / f"{TABLE}_classes.csv", index=False)
        for run, test, future in pending:
            store(run, test, *future.result())

    summary = summarise()
    summary.to_csv(RESULTS / f"{TABLE}_differences.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
