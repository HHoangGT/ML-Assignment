"""Build configs/paddy_split.csv: the fixed train and test part of every distinct Paddy Doctor photo.

The photos were taken in bursts, so many show the same plant from the same angle. A random split
puts such photos on both sides: 61% of the test images then have a near copy in the train part. Here
all photos of a burst go to one side. The rule also links some different plants that look alike, up to
269 photos in one group. That makes the test stricter and does not change the order of the models.
"""

from hashlib import md5
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

from data import PADDY_SPLIT, read_paddy_table

NEAR_COPY = 0.9  # pixel correlation of 32x32 thumbnails; pairs above it looked like the same plant


def thumbnail(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32)
    centred = pixels.ravel() - pixels.mean()
    return centred / np.linalg.norm(centred)


def burst_groups(thumbnails: np.ndarray, session: np.ndarray) -> np.ndarray:
    """Group number of every photo. Near copies from the same session are linked, also through other photos."""
    linked = (thumbnails @ thumbnails.T > NEAR_COPY) & (session[:, None] == session)
    return connected_components(linked, directed=False)[1]


def split_by_group(labels: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """The part of every photo, "train" or "test". The test part is one stratified fold of five."""
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    _, test = next(folds.split(labels, labels, groups))
    split = np.full(len(labels), "train", dtype=object)
    split[test] = "test"
    return split


def main() -> None:
    table = read_paddy_table()
    digests = table["path"].map(lambda path: md5(path.read_bytes()).hexdigest())
    table = table[~digests.duplicated()].reset_index(drop=True)
    session = table.groupby(["variety", "age"]).ngroup().to_numpy()
    table["group"] = burst_groups(np.stack([thumbnail(path) for path in table["path"]]), session)
    table["split"] = split_by_group(table["label"].to_numpy(), table["group"].to_numpy())
    table[["image_id", "group", "split"]].to_csv(PADDY_SPLIT, index=False)
    print(f"{table['group'].nunique()} groups, images per part: {table['split'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
