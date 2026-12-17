"""Stored features of the frozen backbones, one file per dataset and backbone."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from paths import EMBEDDINGS


@dataclass(frozen=True)
class Embeddings:
    train: dict[str, np.ndarray]  # float32, aligned with Dataset.train
    test: dict[str, np.ndarray]


def embeddings_path(dataset: str, backbone: str) -> Path:
    return EMBEDDINGS / dataset / f"{backbone}.npz"


def save_embeddings(dataset: str, backbone: str, emb: Embeddings) -> None:
    path = embeddings_path(dataset, backbone)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"{part}/{name}": x for part in ("train", "test") for name, x in getattr(emb, part).items()}
    # extract.py skips files that exist, so an interrupted write must not leave one.
    partial = path.with_suffix(".partial.npz")
    np.savez(partial, **arrays)
    partial.rename(path)


def load_embeddings(dataset: str, backbone: str) -> Embeddings:
    parts: dict[str, dict[str, np.ndarray]] = {"train": {}, "test": {}}
    with np.load(embeddings_path(dataset, backbone)) as file:
        for key in file.files:
            part, name = key.split("/")
            parts[part][name] = file[key]
    return Embeddings(**parts)
