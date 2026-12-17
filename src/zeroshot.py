"""Zero-shot CLIP: the text embeddings of the class names classify the stored image features."""

from collections.abc import Sequence

import clip
import numpy as np
import torch
import yaml
from torch import Tensor
from torch.nn.functional import normalize

from data import load_dataset
from embeddings import load_embeddings
from metrics import score
from paths import CONFIGS, PRETRAINED
from tables import finished, record


def build_prompts(
    classes: Sequence[str],
    templates: Sequence[str],
    class_names: Sequence[str] = (),
    class_prompts: dict[str, str] | None = None,
) -> list[list[str]]:
    """Prompts of each class, in label order.

    class_names: another spelling of the classes, in any order.
    class_prompts: classes whose prompt does not follow the templates.
    """
    spelling = {name.lower(): name for name in class_names or classes}
    fixed = class_prompts or {}
    return [
        [fixed[name]] if name in fixed else [template.format(spelling[name.lower()]) for template in templates]
        for name in classes
    ]


def class_weights(embeddings: Sequence[Tensor]) -> Tensor:
    """One unit vector per class from its (prompts, dim) text embeddings.

    CLIP/notebooks/Prompt_Engineering_for_ImageNet.ipynb, zeroshot_classifier.
    """
    return normalize(torch.stack([normalize(x, dim=-1).mean(dim=0) for x in embeddings]), dim=-1)


def classify(features: Tensor, weights: Tensor) -> np.ndarray:
    return (normalize(features, dim=-1) @ weights.T).argmax(dim=-1).cpu().numpy()


@torch.inference_mode()
def main() -> None:
    config = yaml.safe_load((CONFIGS / "zeroshot.yaml").read_text())
    torch.backends.cudnn.allow_tf32 = False  # as in extract.py

    datasets = {name: load_dataset(name) for name in config["datasets"]}
    for backbone, clip_name in config["backbones"].items():
        # Loaded on the CPU the weights are float32, on the GPU they would be float16.
        model = clip.load(clip_name, device="cpu", download_root=str(PRETRAINED))[0].to("cuda")
        for name, settings in config["datasets"].items():
            dataset = datasets[name]
            features = torch.from_numpy(load_embeddings(name, backbone).test["post_proj"]).to("cuda")
            for prompt_set, templates in settings["prompts"].items():
                run = {"backbone": backbone, "dataset": name, "prompts": prompt_set}
                if finished("zero_shot", run):
                    continue
                prompts = build_prompts(
                    dataset.classes, templates, settings.get("class_names", ()), settings.get("class_prompts")
                )
                weights = class_weights([model.encode_text(clip.tokenize(texts).to("cuda")) for texts in prompts])
                predictions = classify(features, weights)

                value = score(dataset.metric, dataset.test.labels, predictions)
                paper = settings["paper"][backbone] if prompt_set == "ensemble" else None
                values = {
                    "templates": len(templates),
                    "metric": dataset.metric,
                    "value": round(value, 2),
                    "paper": "" if paper is None else paper,
                    "difference": "" if paper is None else round(value - paper, 2),
                    "macro_f1": round(score("macro_f1", dataset.test.labels, predictions), 2),
                }
                record("zero_shot", run, values, predictions)
                print(run | values, flush=True)


if __name__ == "__main__":
    main()
