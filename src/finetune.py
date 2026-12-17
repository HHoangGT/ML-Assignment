"""Fine-tune whole backbones from their linear probe.

The learning rate is chosen inside the labelled subset of seed 0 and used for every seed.
"""

import argparse
import json
import math
import os
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from dinov2.models.vision_transformer import DinoVisionTransformer
from torch import Tensor, nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Subset
from torchvision.models import ResNet, resnet50
from torchvision.transforms import Compose, RandomCrop, RandomHorizontalFlip, RandomResizedCrop, ToTensor

from backbones import IMAGENET_TRANSFORM, Backbone, load_backbone
from classifiers import fit_logreg, select_C
from data import Dataset, ImageSet, TorchImages, load_dataset
from embeddings import load_embeddings
from metrics import Metric, score
from paths import CHECKPOINTS, CONFIGS, PREDICTIONS, RESULTS
from splits import holdout, label_subset

RESULT_FOLDER = RESULTS / "finetune"
FROM_SCRATCH = "scratch_rn50"
TUNING_HOLDOUT = 0.2
EVAL_BATCH = 256
ALIGNMENT_IMAGES = 16
LOGGED_LOSSES = 20

# Parameters in front of the first transformer block, in clip.model and in dinov2.
VIT_INPUT_LAYERS = (
    *("class_embedding", "positional_embedding", "conv1", "ln_pre"),
    *("cls_token", "pos_embed", "mask_token", "patch_embed"),
)
LAYER_DECAY = 0.65


@dataclass(frozen=True)
class Run:
    stage: Literal["tune", "final"]
    backbone: str
    dataset: str
    fraction: float
    seed: int
    learning_rate: float

    @property
    def stem(self) -> str:
        return f"{self.stage}_{self.backbone}_{self.dataset}_{self.fraction}_{self.seed}"

    @property
    def name(self) -> str:
        return f"{self.stem}_{self.learning_rate}" if self.stage == "tune" else self.stem

    @property
    def result(self) -> Path:
        return RESULT_FOLDER / f"{self.name}.json"


class Classifier(nn.Module):
    def __init__(self, backbone: Backbone, head: nn.Linear) -> None:
        super().__init__()
        self.module = backbone.module.requires_grad_(True)
        self.head = head
        self.features = lambda images: backbone.embed(images)[backbone.probe_feature]

    def forward(self, images: Tensor) -> Tensor:
        return self.head(self.features(images))


def rows_of(run: Run, dataset: Dataset) -> tuple[np.ndarray, ImageSet, np.ndarray]:
    """(training rows, scored images, scored rows). A tuning run is scored inside its labelled subset."""
    labels = dataset.train.labels
    subset = label_subset(labels, run.fraction, run.seed)
    if run.stage == "final":
        return subset, dataset.test, np.arange(len(dataset.test.labels))
    fit, val = holdout(labels[subset], TUNING_HOLDOUT, run.seed)
    return subset[fit], dataset.train, subset[val]


def random_resnet50() -> Backbone:
    module = resnet50()
    module.fc = nn.Identity()
    return Backbone(FROM_SCRATCH, module, IMAGENET_TRANSFORM, lambda images: {"pool": module(images)}, "pool")


def fix_position_grid(module: DinoVisionTransformer) -> None:
    """Resize the position embedding to the 224 pixel grid once.

    DINOv2 resizes it in every forward pass, and PyTorch has no deterministic backward pass for that.
    """
    side = 224
    tokens = torch.empty(1, (side // module.patch_size) ** 2 + 1, module.embed_dim)
    module.pos_embed = nn.Parameter(module.interpolate_pos_encoding(tokens, side, side))


def probe_head(x: np.ndarray, y: np.ndarray, C: float) -> nn.Linear:
    """Logistic regression as a layer. y must hold every class, so that output i is class i."""
    probe = fit_logreg(x, y, C).model
    head = nn.Linear(x.shape[1], len(probe.classes_))
    head.load_state_dict({"weight": probe.coef_.float(), "bias": probe.intercept_.float()})
    return head


def head_C(run: Run, x: np.ndarray, y: np.ndarray, metric: Metric) -> float:
    """select_C can take minutes, and the tuning runs of one combination share their rows."""
    sibling = next(RESULT_FOLDER.glob(f"{run.stem}*.json"), None)
    return json.loads(sibling.read_text())["head_C"] if sibling else select_C(x, y, run.seed, metric)


@torch.inference_mode()
def check_alignment(backbone: Backbone, images: ImageSet, rows: np.ndarray, x: np.ndarray) -> None:
    """Stop when the stored features belong to other images, for example after a new train and test split."""
    sample = np.linspace(0, len(rows) - 1, ALIGNMENT_IMAGES, dtype=int)
    pixels = torch.stack([TorchImages(images, backbone.transform)[row][0] for row in rows[sample]])
    live = backbone.embed(pixels.to("cuda"))[backbone.probe_feature].cpu()
    similarity = F.cosine_similarity(live, torch.from_numpy(x[sample]))
    if similarity.min() < 0.999:
        raise ValueError(f"the stored features of {backbone.name} do not match the images: {similarity.tolist()}")


def build_model(run: Run, dataset: Dataset, rows: np.ndarray) -> tuple[Classifier, Backbone, float | None]:
    """The model on the GPU before its first step, and the C of the probe its head comes from."""
    if run.backbone == FROM_SCRATCH:
        backbone = random_resnet50()
        return Classifier(backbone, nn.Linear(2048, len(dataset.classes))).to("cuda"), backbone, None
    backbone = load_backbone(run.backbone)
    if isinstance(backbone.module, DinoVisionTransformer):
        fix_position_grid(backbone.module)
    backbone.module.to("cuda")
    x, y = load_embeddings(run.dataset, run.backbone).train[backbone.probe_feature][rows], dataset.train.labels[rows]
    check_alignment(backbone, dataset.train, rows, x)
    C = head_C(run, x, y, dataset.metric)
    return Classifier(backbone, probe_head(x, y, C)).to("cuda"), backbone, C


def train_transform(backbone: Backbone) -> Callable:
    resize, *_, normalize = backbone.transform.transforms
    if isinstance(backbone.module, ResNet):
        # An eighth of the side is the padding of 4 pixels on 32 that is usual for CIFAR (He et al. 2016).
        crop = [resize, RandomCrop(resize.size, padding=resize.size // 8)]
    else:
        crop = [RandomResizedCrop(resize.size, scale=(0.25, 1), interpolation=resize.interpolation)]
    return Compose([*crop, RandomHorizontalFlip(), ToTensor(), normalize])


def draw_batches(rows: np.ndarray, batch_size: int, steps: int, generator: torch.Generator) -> list[list[int]]:
    """Consecutive shuffled epochs cut into batches; a batch may span two epochs."""
    epochs = math.ceil(steps * batch_size / len(rows))
    order = torch.cat([torch.randperm(len(rows), generator=generator) for _ in range(epochs)])
    return rows[order[: steps * batch_size].numpy()].reshape(steps, batch_size).tolist()


def vit_parameter_groups(model: Classifier, learning_rate: float) -> list[dict]:
    """One group per parameter: layer-wise decay, and no weight decay on biases, norms and embeddings (as in BEiT)."""
    names = dict(model.named_parameters())
    blocks = {name: int(match[1]) for name in names if (match := re.search(r"blocks\.(\d+)\.", name))}
    top = max(blocks.values()) + 2
    groups = []
    for name, parameter in names.items():
        is_input = any(part in name for part in VIT_INPUT_LAYERS)
        layer = blocks[name] + 1 if name in blocks else 0 if is_input else top
        no_decay = parameter.ndim == 1 or re.search("embedding|_token|pos_embed", name)
        groups.append(
            {
                "params": [parameter],
                "lr": learning_rate * LAYER_DECAY ** (top - layer),
                "weight_decay": 0.0 if no_decay else 0.05,
            }
        )
    return groups


def cosine(warmup: int, steps: int) -> Callable[[int], float]:
    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / (steps - warmup)))

    return factor


def train(model: Classifier, loader: DataLoader, learning_rate: float, epoch_steps: float) -> list[float]:
    """Train for one pass over the loader and return the loss of every step."""
    steps = len(loader)
    is_vit = not isinstance(model.module, ResNet)
    # A quarter more images per second for ResNet-50.
    memory_format = torch.contiguous_format if is_vit else torch.channels_last
    model.to(memory_format=memory_format)
    if is_vit:
        optimizer = torch.optim.AdamW(vit_parameter_groups(model, learning_rate))
        schedule = LambdaLR(optimizer, cosine(steps // 10, steps))
    else:
        optimizer = torch.optim.SGD(model.parameters(), learning_rate, momentum=0.9, nesterov=True, weight_decay=1e-4)
        schedule = LambdaLR(optimizer, cosine(0, steps))
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.momentum = min(10 / epoch_steps, 0.1)  # SimCLR Appendix B.8.1

    model.train()
    losses = []
    for images, labels in loader:
        with torch.autocast("cuda", torch.bfloat16):
            logits = model(images.to("cuda", non_blocking=True, memory_format=memory_format))
        loss = F.cross_entropy(logits.float(), labels.to("cuda"), label_smoothing=0.1 if is_vit else 0.0)
        optimizer.zero_grad()
        loss.backward()
        if is_vit:
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        losses.append(loss.detach())
    return torch.stack(losses).tolist()


@torch.inference_mode()
def predict(model: Classifier, backbone: Backbone, images: ImageSet, rows: np.ndarray, workers: int) -> np.ndarray:
    """Predicted classes in float32, the precision of the stored embeddings."""
    model.eval()
    loader = DataLoader(Subset(TorchImages(images, backbone.transform), rows), EVAL_BATCH, num_workers=workers)
    return torch.cat([model(pixels.to("cuda")).argmax(dim=1) for pixels, _ in loader]).cpu().numpy()


def execute(run: Run, dataset: Dataset, steps: int, batch_size: int, workers: int) -> None:
    start = time.perf_counter()
    torch.manual_seed(run.seed)
    generator = torch.Generator().manual_seed(run.seed)
    rows, scored, scored_rows = rows_of(run, dataset)
    model, backbone, C = build_model(run, dataset, rows)
    loader = DataLoader(
        TorchImages(dataset.train, train_transform(backbone)),
        batch_sampler=draw_batches(rows, batch_size, steps, generator),
        num_workers=workers,
        pin_memory=True,
        generator=generator,
    )
    torch.cuda.reset_peak_memory_stats()
    train_start = time.perf_counter()
    losses = train(model, loader, run.learning_rate, len(rows) / batch_size)
    train_seconds = time.perf_counter() - train_start
    peak_memory = torch.cuda.max_memory_allocated()

    predictions = predict(model, backbone, scored, scored_rows, workers)
    labels = scored.labels[scored_rows]
    result = asdict(run) | {
        "images": len(rows),
        "steps": steps,
        "batch_size": batch_size,
        "head_C": C,
        "metric": dataset.metric,
        "value": score(dataset.metric, labels, predictions),
        "macro_f1": score("macro_f1", labels, predictions),
        "seconds": round(time.perf_counter() - start, 1),
        "images_per_second": round(steps * batch_size / train_seconds, 1),
        "peak_gpu_memory_mib": round(peak_memory / 2**20),
        "loss": {int(step): round(losses[step], 4) for step in np.linspace(0, steps - 1, LOGGED_LOSSES, dtype=int)},
    }
    if run.stage == "final":
        path = PREDICTIONS / "finetune" / f"{run.name}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, predictions.astype(np.int16))
        if run.seed == 0:
            CHECKPOINTS.mkdir(parents=True, exist_ok=True)
            weights = {name: x.half() if x.is_floating_point() else x for name, x in model.state_dict().items()}
            torch.save(weights, CHECKPOINTS / f"{run.name}.pt")
    # A run whose result exists is skipped, so the result comes last and in one piece.
    path = run.result
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(result, indent=2) + "\n")
    partial.rename(path)
    print({key: value for key, value in result.items() if key != "loss"}, flush=True)


def best_learning_rate(values: dict[float, float]) -> float:
    # max keeps the first of equal values, hence the ascending order.
    return max(sorted(values), key=values.__getitem__)


def main() -> None:
    config = yaml.safe_load((CONFIGS / "finetune.yaml").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbones", nargs="+", choices=config["backbones"], default=list(config["backbones"]))
    parser.add_argument("--datasets", nargs="+", choices=config["datasets"], default=config["datasets"])
    parser.add_argument("--fractions", nargs="+", type=float, choices=config["fractions"], default=config["fractions"])
    args = parser.parse_args()

    # The probe was fitted on features extracted without TF32.
    torch.backends.cudnn.allow_tf32 = False
    # Runs with one seed give equal numbers. Flash attention is not deterministic without this.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)

    for dataset_name in args.datasets:
        dataset = load_dataset(dataset_name)

        def value(run: Run) -> float:
            if not run.result.exists():
                steps = config["backbones"][run.backbone].get("steps", config["steps"])[run.fraction]
                execute(run, dataset, steps, config["batch_size"], config["workers"])
            return json.loads(run.result.read_text())["value"]

        for backbone in args.backbones:
            settings = config["backbones"][backbone]
            if dataset_name not in settings["datasets"]:
                continue
            for fraction in args.fractions:
                tuned = {
                    rate: value(Run("tune", backbone, dataset_name, fraction, 0, rate))
                    for rate in settings["learning_rates"]
                }
                for seed in config["seeds"]:
                    value(Run("final", backbone, dataset_name, fraction, seed, best_learning_rate(tuned)))


if __name__ == "__main__":
    main()
