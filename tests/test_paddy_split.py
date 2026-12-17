import numpy as np
import pandas as pd

from data import PADDY_SPLIT
from paddy_split import burst_groups, split_by_group


def test_near_copies_of_one_session_share_a_group() -> None:
    rng = np.random.default_rng(0)
    plants = rng.normal(size=(4, 3072))
    photos = np.repeat(plants, 2, axis=0) + 0.1 * rng.normal(size=(8, 3072))
    photos -= photos.mean(axis=1, keepdims=True)
    photos /= np.linalg.norm(photos, axis=1, keepdims=True)
    session = np.array([0, 0, 0, 0, 1, 1, 1, 2])

    a, b, c, d, e, f, g, h = burst_groups(photos, session)

    assert a == b and c == d and e == f
    assert len({a, c, e, g, h}) == 5  # g and h show one plant, but come from different sessions


def test_the_committed_split_keeps_groups_whole_and_holds_out_a_fifth() -> None:
    table = pd.read_csv(PADDY_SPLIT)
    assert table["image_id"].is_unique
    assert table.groupby("group")["split"].nunique().max() == 1
    assert 0.19 < (table["split"] == "test").mean() < 0.21


def test_every_class_is_held_out_in_proportion() -> None:
    labels = np.repeat(["a", "b", "c"], [300, 100, 50])
    groups = np.arange(450) // 3
    split = split_by_group(labels, groups)
    for label, count in (("a", 60), ("b", 20), ("c", 10)):
        assert abs((split[labels == label] == "test").sum() - count) <= 3
