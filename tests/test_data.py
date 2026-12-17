from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

import data
from data import ImageSet, TorchImages, load_dataset, paddy_metadata

COUNTS = {"tungro": 10, "bacterial_leaf_blight": 20, "normal": 5}


@pytest.fixture
def paddy_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A tiny copy of the Kaggle layout. The gray level of an image is its age. The split table leaves out 1.png."""
    monkeypatch.setattr(data, "RAW_DATA", tmp_path)
    labels = np.random.default_rng(0).permutation(np.repeat(list(COUNTS), list(COUNTS.values())))
    labels = np.insert(labels, 1, labels[0])
    ages = [40, 40, *range(41, 75)]
    rows = []
    for row, (label, age) in enumerate(zip(labels, ages)):
        folder = tmp_path / "paddy" / "train_images" / label
        folder.mkdir(parents=True, exist_ok=True)
        Image.new("L", (4, 4), age).save(folder / f"{row}.png")
        rows.append({"image_id": f"{row}.png", "label": label, "variety": "ADT45", "age": age})
    pd.DataFrame(rows).to_csv(tmp_path / "paddy" / "train.csv", index=False)
    split = [(row["image_id"], i // 2, "test" if i % 3 == 0 else "train") for i, row in enumerate(rows) if i != 1]
    # The order of the split table must not matter.
    monkeypatch.setattr(data, "PADDY_SPLIT", tmp_path / "paddy_split.csv")
    pd.DataFrame(split[::-1], columns=["image_id", "group", "split"]).to_csv(data.PADDY_SPLIT, index=False)


def test_paddy_images_labels_and_metadata_are_aligned(paddy_folder: None) -> None:
    dataset = load_dataset("paddy")
    table = paddy_metadata()
    assert dataset.classes == ("bacterial leaf blight", "normal", "tungro")
    for split, image_set in (("train", dataset.train), ("test", dataset.test)):
        rows = table[table["split"] == split]
        samples = TorchImages(image_set, pil_to_tensor)
        assert len(samples) == len(rows)
        for (pixels, label), (_, expected) in zip(samples, rows.iterrows()):
            assert pixels.shape == (3, 4, 4)
            assert (pixels == expected["age"]).all()
            assert dataset.classes[label] == expected["label"].replace("_", " ")


def test_paddy_images_outside_the_split_table_are_dropped(paddy_folder: None) -> None:
    table = paddy_metadata()
    assert len(table) == sum(COUNTS.values())
    assert "1.png" not in set(table["image_id"])


def test_array_images_keep_their_channel_order() -> None:
    red = np.zeros((1, 2, 2, 3), dtype=np.uint8)
    red[..., 0] = 255
    pixels, label = TorchImages(ImageSet(red, np.array([7])), pil_to_tensor)[0]
    assert pixels[:, 0, 0].tolist() == [255, 0, 0]
    assert label == 7
