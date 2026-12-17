"""Embed every dataset with the frozen backbones and record what each run costs."""

import argparse
import json
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from backbones import Backbone, load_backbone
from data import ImageSet, TorchImages, load_dataset
from embeddings import Embeddings, embeddings_path, save_embeddings
from paths import CONFIGS, RESULTS


@torch.inference_mode()
def embed_images(
    backbone: Backbone, images: ImageSet, batch_size: int, workers: int, device: str
) -> dict[str, np.ndarray]:
    """Features in the order of images."""
    loader = DataLoader(TorchImages(images, backbone.transform), batch_size, num_workers=workers, pin_memory=True)
    batches = [
        {name: x.cpu() for name, x in backbone.embed(pixels.to(device, non_blocking=True)).items()}
        for pixels, _ in loader
    ]
    return {name: torch.cat([batch[name] for batch in batches]).numpy() for name in batches[0]}


def extract(dataset_name: str, backbone: Backbone, batch_size: int, workers: int) -> None:
    dataset = load_dataset(dataset_name)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    emb = Embeddings(
        train=embed_images(backbone, dataset.train, batch_size, workers, "cuda"),
        test=embed_images(backbone, dataset.test, batch_size, workers, "cuda"),
    )
    seconds = time.perf_counter() - start  # includes image decoding and resizing

    images = len(dataset.train.labels) + len(dataset.test.labels)
    row = {
        "backbone": backbone.name,
        "dataset": dataset_name,
        "parameters": sum(p.numel() for p in backbone.module.parameters()),
        "feature_dims": {name: x.shape[1] for name, x in emb.train.items()},
        "images": images,
        "seconds": round(seconds, 1),
        "images_per_second": round(images / seconds, 1),
        "peak_gpu_memory_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        "gpu": torch.cuda.get_device_name(),
    }
    # Two processes run at once, so each run has its own file. It comes before the
    # embeddings: a run that stops in between is repeated, not skipped without a row.
    path = RESULTS / "extraction" / f"{dataset_name}_{backbone.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row, indent=2) + "\n")
    save_embeddings(dataset_name, backbone.name, emb)
    print(row, flush=True)


def main() -> None:
    config = yaml.safe_load((CONFIGS / "extract.yaml").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbones", nargs="+", choices=config["backbones"], default=config["backbones"])
    args = parser.parse_args()

    # On by default for convolutions, where it moves the CLIP ViT-B/32 features of CIFAR-10 by 0.1%
    # for the median image and by up to 24% for single images.
    torch.backends.cudnn.allow_tf32 = False

    for name in args.backbones:
        missing = [dataset for dataset in config["datasets"] if not embeddings_path(dataset, name).exists()]
        if missing:
            backbone = load_backbone(name)
            backbone.module.to("cuda")
            for dataset in missing:
                extract(dataset, backbone, config["batch_size"], config["workers"])


if __name__ == "__main__":
    main()
