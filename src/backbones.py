"""Pretrained image encoders behind one interface: an image transform and named features."""

from collections.abc import Callable
from dataclasses import dataclass

import clip
import torch
from dinov2.hub import backbones as dinov2_hub
from PIL.Image import Image
from torch import Tensor, nn
from torchvision.models import resnet50
from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToTensor

from paths import PRETRAINED


@dataclass(frozen=True)
class Backbone:
    name: str
    module: nn.Module  # eval mode, float32, gradients off
    transform: Callable[[Image], Tensor]
    embed: Callable[[Tensor], dict[str, Tensor]]  # feature name -> (batch, dim)
    probe_feature: str  # the feature the paper probes


# SimCLR Appendix B.8.1. dinov2/eval/log_regression.py also uses resize_size=224, not the default of 256.
# VISSL's SimCLR config (simclr_8node_resnet.yaml) normalizes with the same statistics.
IMAGENET_TRANSFORM = Compose(
    [
        Resize(224, interpolation=InterpolationMode.BICUBIC),
        CenterCrop(224),
        ToTensor(),
        Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
)


def _load_weights(filename: str) -> dict:
    return torch.load(PRETRAINED / filename, map_location="cpu", weights_only=True)


def _clip(name: str, clip_name: str) -> Backbone:
    model, preprocess = clip.load(clip_name, device="cpu", download_root=str(PRETRAINED))
    visual = model.visual.eval().requires_grad_(False)
    captured: dict[str, Tensor] = {}
    visual.ln_post.register_forward_hook(lambda module, inputs, output: captured.update(pre_proj=output))

    def embed(images: Tensor) -> dict[str, Tensor]:
        post_proj = visual(images)
        return {"pre_proj": captured["pre_proj"], "post_proj": post_proj}

    # CLIP Appendix A.3 probes the features before the projection.
    return Backbone(name, visual, preprocess, embed, probe_feature="pre_proj")


def _dinov2(name: str) -> Backbone:
    # The hub loader would copy the weights into ~/.cache, so load the file here.
    module = getattr(dinov2_hub, name)(pretrained=False)
    module.load_state_dict(_load_weights(f"{name}_pretrain.pth"))
    module.eval().requires_grad_(False)

    def embed(images: Tensor) -> dict[str, Tensor]:
        tokens = module.forward_features(images)
        return {"cls": tokens["x_norm_clstoken"], "patch_mean": tokens["x_norm_patchtokens"].mean(dim=1)}

    return Backbone(name, module, IMAGENET_TRANSFORM, embed, probe_feature="cls")


def _resnet50(name: str, trunk: dict[str, Tensor]) -> Backbone:
    module = resnet50()
    module.fc = nn.Identity()
    module.load_state_dict(trunk)
    module.eval().requires_grad_(False)
    return Backbone(name, module, IMAGENET_TRANSFORM, lambda images: {"pool": module(images)}, probe_feature="pool")


def _sup_rn50() -> Backbone:
    weights = _load_weights("resnet50-0676ba61.pth")
    return _resnet50("sup_rn50", {key: value for key, value in weights.items() if not key.startswith("fc.")})


def _simclr_rn50() -> Backbone:
    checkpoint = _load_weights("simclr_rn50_1000ep_vissl.torch")
    trunk = checkpoint["classy_state_dict"]["base_model"]["model"]["trunk"]
    return _resnet50("simclr_rn50", {key.removeprefix("_feature_blocks."): value for key, value in trunk.items()})


BACKBONES: dict[str, Callable[[], Backbone]] = {
    "clip_vitb16": lambda: _clip("clip_vitb16", "ViT-B/16"),
    "clip_vitb32": lambda: _clip("clip_vitb32", "ViT-B/32"),
    "dinov2_vitb14": lambda: _dinov2("dinov2_vitb14"),
    "dinov2_vits14": lambda: _dinov2("dinov2_vits14"),
    "simclr_rn50": _simclr_rn50,
    "sup_rn50": _sup_rn50,
}


def load_backbone(name: str) -> Backbone:
    return BACKBONES[name]()
