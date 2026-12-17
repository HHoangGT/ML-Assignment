"""Datasets as aligned images and labels, with a fixed train and test part."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import md5
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.datasets import CIFAR10, CIFAR100, OxfordIIITPet

from metrics import Metric
from paths import RAW_DATA
from splits import holdout


@dataclass(frozen=True)
class ImageSet:
    images: Sequence[Path] | np.ndarray  # file paths, or uint8 NHWC for CIFAR
    labels: np.ndarray  # int64, shape (n,)


@dataclass(frozen=True)
class Dataset:
    name: str
    classes: tuple[str, ...]  # index = label
    metric: Metric
    train: ImageSet
    test: ImageSet


def _cifar(name: str, source: type[CIFAR10]) -> Dataset:
    train, test = (source(RAW_DATA, train=is_train, download=True) for is_train in (True, False))
    return Dataset(
        name=name,
        classes=tuple(c.replace("_", " ") for c in train.classes),
        metric="accuracy",
        train=ImageSet(train.data, np.array(train.targets, dtype=np.int64)),
        test=ImageSet(test.data, np.array(test.targets, dtype=np.int64)),
    )


def _pets() -> Dataset:
    train, test = (OxfordIIITPet(RAW_DATA, split=split, download=True) for split in ("trainval", "test"))
    return Dataset(
        name="pets",
        classes=tuple(train.classes),
        metric="mean_per_class",
        train=ImageSet(train._images, np.array(train._labels, dtype=np.int64)),
        test=ImageSet(test._images, np.array(test._labels, dtype=np.int64)),
    )


def paddy_metadata() -> pd.DataFrame:
    """train.csv in file order (image_id, label, variety, age), plus the path and part of each image.

    The rows with split == "train" are aligned with Dataset.train, and the same holds for "test".
    """
    table = pd.read_csv(RAW_DATA / "paddy" / "train.csv")
    folder = RAW_DATA / "paddy" / "train_images"
    table["path"] = [folder / label / image_id for label, image_id in zip(table["label"], table["image_id"])]
    # 74 files are exact copies of another one. Split at random, 24 test images would also be in train.
    digests = table["path"].map(lambda path: md5(path.read_bytes()).hexdigest())
    table = table[~digests.duplicated()].reset_index(drop=True)
    # Kaggle publishes no labels for its test images, so 20% of the labelled ones become the test set.
    _, test = holdout(table["label"].to_numpy(), 0.2, seed=0)
    table["split"] = "train"
    table.loc[test, "split"] = "test"
    return table


def _paddy() -> Dataset:
    table = paddy_metadata()
    folders = sorted(table["label"].unique())

    def part(split: str) -> ImageSet:
        rows = table[table["split"] == split]
        return ImageSet(rows["path"].tolist(), rows["label"].map(folders.index).to_numpy(dtype=np.int64))

    return Dataset(
        name="paddy",
        classes=tuple(folder.replace("_", " ") for folder in folders),
        metric="accuracy",
        train=part("train"),
        test=part("test"),
    )


DATASETS: dict[str, Callable[[], Dataset]] = {
    "cifar10": lambda: _cifar("cifar10", CIFAR10),
    "cifar100": lambda: _cifar("cifar100", CIFAR100),
    "pets": _pets,
    "paddy": _paddy,
}


def load_dataset(name: str) -> Dataset:
    return DATASETS[name]()


class TorchImages(torch.utils.data.Dataset):
    def __init__(self, image_set: ImageSet, transform: Callable[[Image.Image], torch.Tensor]) -> None:
        self.image_set = image_set
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_set.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = self.image_set.images[index]
        image = Image.fromarray(image) if isinstance(image, np.ndarray) else Image.open(image)
        return self.transform(image.convert("RGB")), int(self.image_set.labels[index])
