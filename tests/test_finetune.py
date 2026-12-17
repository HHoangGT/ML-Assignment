"""A tiny CLIP encoder runs through the whole script: no downloads, no real embeddings."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from clip.model import VisionTransformer
from dinov2.hub.backbones import dinov2_vits14
from torch import Tensor, nn
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor

import finetune
from backbones import Backbone
from data import Dataset, ImageSet
from embeddings import Embeddings
from extract import embed_images
from finetune import Classifier, Run, best_learning_rate, build_model, draw_batches, predict, vit_parameter_groups

SIZE = 16


def tiny_backbone(name: str = "tiny") -> Backbone:
    torch.manual_seed(0)
    module = VisionTransformer(SIZE, patch_size=8, width=64, layers=2, heads=1, output_dim=8).requires_grad_(False)
    module.proj = None

    def embed(images: Tensor) -> dict[str, Tensor]:
        return {"pre_proj": module(images)}

    transform = Compose([Resize(SIZE), CenterCrop(SIZE), ToTensor(), Normalize((0.5,) * 3, (0.5,) * 3)])
    return Backbone(name, module.eval(), transform, embed, "pre_proj")


def colours(n: int, seed: int) -> ImageSet:
    rng = np.random.default_rng(seed)
    labels = rng.permutation(np.arange(n) % 3)
    images = rng.integers(0, 120, (n, 8, 8, 3))
    images[np.arange(n), :, :, labels] += 60
    return ImageSet(images.astype(np.uint8), labels)


@pytest.fixture
def toy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Dataset:
    dataset = Dataset("toy", ("r", "g", "b"), "accuracy", colours(150, 0), colours(60, 1))
    backbone = tiny_backbone()
    backbone.module.to("cuda")
    features = [embed_images(backbone, part, 32, 0, "cuda") for part in (dataset.train, dataset.test)]
    config = {
        "datasets": ["toy"],
        "fractions": [0.2],
        "seeds": [0, 1],
        "batch_size": 8,
        "steps": {0.2: 20},
        "workers": 2,
        "backbones": {"tiny": {"datasets": ["toy"], "learning_rates": [1e-4, 1e-3]}},
    }
    (tmp_path / "finetune.yaml").write_text(json.dumps(config).replace('"0.2"', "0.2"))
    monkeypatch.setattr(finetune, "load_dataset", lambda name: dataset)
    monkeypatch.setattr(finetune, "load_backbone", tiny_backbone)
    monkeypatch.setattr(finetune, "load_embeddings", lambda dataset, backbone: Embeddings(*features))
    monkeypatch.setattr(finetune, "CONFIGS", tmp_path)
    monkeypatch.setattr(finetune, "RESULT_FOLDER", tmp_path / "results")
    monkeypatch.setattr(finetune, "PREDICTIONS", tmp_path)
    monkeypatch.setattr(finetune, "CHECKPOINTS", tmp_path / "model" / "checkpoints")
    return dataset


def test_the_model_starts_as_the_probe(toy: Dataset) -> None:
    rows = np.arange(0, 150, 2)
    model, backbone, C = build_model(Run("final", "tiny", "toy", 0.5, 0, 1e-4), toy, rows)
    emb = finetune.load_embeddings("toy", "tiny")
    probe = finetune.fit_logreg(emb.train["pre_proj"][rows], toy.train.labels[rows], C)
    predictions = predict(model, backbone, toy.test, np.arange(60), workers=0)
    np.testing.assert_array_equal(predictions, probe.predict(emb.test["pre_proj"]))
    assert len(set(predictions)) == 3


def test_features_of_other_images_are_refused(toy: Dataset, monkeypatch: pytest.MonkeyPatch) -> None:
    emb = finetune.load_embeddings("toy", "tiny")
    shifted = Embeddings({"pre_proj": np.roll(emb.train["pre_proj"], 1, axis=0)}, emb.test)
    monkeypatch.setattr(finetune, "load_embeddings", lambda dataset, backbone: shifted)
    with pytest.raises(ValueError, match="do not match"):
        build_model(Run("final", "tiny", "toy", 0.5, 0, 1e-4), toy, np.arange(50))


def test_the_script_tunes_without_test_images_and_resumes(
    toy: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.argv", ["finetune.py"])
    scored = []

    def spy(model, backbone, images, rows, workers) -> np.ndarray:
        scored.append(images is toy.test)
        return predict(model, backbone, images, rows, workers)

    monkeypatch.setattr(finetune, "predict", spy)
    finetune.main()
    assert scored == [False, False, True, True]

    results = {path.stem: json.loads(path.read_text()) for path in (tmp_path / "results").iterdir()}
    tuned = {rate: results[f"tune_tiny_toy_0.2_0_{rate}"]["value"] for rate in (1e-4, 1e-3)}
    for seed in (0, 1):
        final = results[f"final_tiny_toy_0.2_{seed}"]
        assert final["learning_rate"] == best_learning_rate(tuned)
        predictions = np.load(tmp_path / "finetune" / f"final_tiny_toy_0.2_{seed}.npy")
        assert final["value"] == pytest.approx(100 * np.mean(predictions == toy.test.labels))
    assert [path.name for path in finetune.CHECKPOINTS.iterdir()] == ["final_tiny_toy_0.2_0.pt"]

    lost = tmp_path / "results" / "final_tiny_toy_0.2_1.json"
    before = json.loads(lost.read_text())
    lost.unlink()
    scored.clear()
    finetune.main()
    assert scored == [True]
    assert json.loads(lost.read_text())["loss"] == before["loss"]


def test_tuning_and_final_rows() -> None:
    labels = np.random.default_rng(0).permutation(np.arange(1000) % 10)
    part = ImageSet(np.zeros((1000, 1, 1, 3), np.uint8), labels)
    dataset = Dataset("toy", tuple("abcdefghij"), "accuracy", part, ImageSet(part.images[:7], labels[:7]))
    fit, scored, val = finetune.rows_of(Run("tune", "", "", 0.1, 0, 0.1), dataset)
    whole, test, _ = finetune.rows_of(Run("final", "", "", 0.1, 0, 0.1), dataset)
    assert scored is dataset.train and test is dataset.test
    assert len(val) == 20 and sorted([*fit, *val]) == whole.tolist()


def test_ties_take_the_smaller_learning_rate() -> None:
    assert best_learning_rate({3e-4: 90.0, 1e-4: 90.0, 3e-5: 80.0}) == 1e-4


def test_batches_use_every_row_equally_often() -> None:
    rows = np.arange(100, 130)
    batches = draw_batches(rows, 8, 15, torch.Generator().manual_seed(0))
    assert [len(batch) for batch in batches] == [8] * 15
    assert np.unique(np.concatenate(batches), return_counts=True)[1].tolist() == [4] * 30


CLIP_LAYERS = {"class_embedding": 0, "conv1.weight": 0, "ln_pre.bias": 0}
CLIP_LAYERS |= {"transformer.resblocks.1.ln_1.bias": 2, "ln_post.bias": 3}
DINOV2_LAYERS = {"cls_token": 0, "pos_embed": 0, "patch_embed.proj.weight": 0}
DINOV2_LAYERS |= {"blocks.0.norm1.bias": 1, "norm.bias": 13}


@pytest.mark.parametrize(
    ("module", "width", "layers"),
    [(tiny_backbone().module, 64, CLIP_LAYERS), (dinov2_vits14(pretrained=False), 384, DINOV2_LAYERS)],
    ids=["clip", "dinov2"],
)
def test_layer_decay_follows_the_depth(module: nn.Module, width: int, layers: dict[str, int]) -> None:
    model = Classifier(Backbone("", module, None, None, ""), nn.Linear(width, 3))
    groups = dict(zip((name for name, _ in model.named_parameters()), vit_parameter_groups(model, 1.0)))
    top = max(layers.values())
    assert groups["head.weight"]["lr"] == 1
    assert groups["head.weight"]["weight_decay"] == 0.05
    for name, layer in layers.items():
        assert groups[f"module.{name}"]["lr"] == pytest.approx(0.65 ** (top - layer))
    for name in layers.keys() - {"conv1.weight", "patch_embed.proj.weight"}:
        assert groups[f"module.{name}"]["weight_decay"] == 0
