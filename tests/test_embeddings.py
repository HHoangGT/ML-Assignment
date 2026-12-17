from pathlib import Path

import numpy as np
import pytest
from torch import nn
from torchvision.transforms import ToTensor

import embeddings
from backbones import Backbone
from data import ImageSet
from embeddings import Embeddings, load_embeddings, save_embeddings
from extract import embed_images


def test_features_keep_the_order_of_the_images() -> None:
    levels = np.random.default_rng(0).permutation(100).astype(np.uint8)
    images = ImageSet(np.broadcast_to(levels[:, None, None, None], (100, 4, 4, 3)).copy(), np.zeros(100, np.int64))
    brightness = Backbone(
        "brightness", nn.Identity(), ToTensor(), lambda x: {"mean": x.mean(dim=(2, 3)) * 255}, "mean"
    )
    features = embed_images(brightness, images, batch_size=7, workers=3, device="cpu")["mean"]
    assert features.dtype == np.float32
    np.testing.assert_allclose(features[:, 0], levels, atol=1e-3)


def test_saved_parts_and_features_are_not_mixed_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embeddings, "EMBEDDINGS", tmp_path)
    emb = Embeddings(
        train={"cls": np.full((3, 2), 1, np.float32), "patch_mean": np.full((3, 2), 2, np.float32)},
        test={"cls": np.full((2, 2), 3, np.float32), "patch_mean": np.full((2, 2), 4, np.float32)},
    )
    save_embeddings("toy", "model", emb)
    loaded = load_embeddings("toy", "model")
    for part in ("train", "test"):
        expected, actual = getattr(emb, part), getattr(loaded, part)
        assert actual.keys() == expected.keys()
        for name in expected:
            np.testing.assert_array_equal(actual[name], expected[name])
    assert [file.name for file in tmp_path.rglob("*.npz")] == ["model.npz"]
