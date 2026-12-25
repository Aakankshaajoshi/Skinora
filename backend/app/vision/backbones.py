"""Backbones used by SKINORA and loaders for their official ImageNet checkpoints."""
from __future__ import annotations

from pathlib import Path

import timm
import torch
import torch.nn as nn

GH = "https://github.com"
# key -> timm name, official weights, modules frozen during fine-tuning
SPECS: dict[str, dict] = {
    "resnet50": {
        "timm": "resnet50",
        "title": "ResNet50",
        "url": f"{GH}/rwightman/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet50_a1_0-14fe96d1.pth",
        "file": "resnet50_a1.pth",
        "frozen": ["conv1", "bn1", "layer1", "layer2"],
        "cam": "layer4",
    },
    "efficientnetv2_s": {
        "timm": "tf_efficientnetv2_s",
        "title": "EfficientNetV2-S",
        "url": f"{GH}/rwightman/pytorch-image-models/releases/download/v0.1-effv2-weights/tf_efficientnetv2_s_21ft1k-d7dafa41.pth",
        "file": "effv2_s_21ft1k.pth",
        "frozen": ["conv_stem", "bn1", "blocks.0", "blocks.1", "blocks.2", "blocks.3"],
        "cam": "conv_head",
    },
    "tinyvit_21m": {
        "timm": "tiny_vit_21m_224",
        "title": "TinyViT-21M",
        "url": f"{GH}/wkcn/TinyViT-model-zoo/releases/download/checkpoints/tiny_vit_21m_22kto1k_distill.pth",
        "file": "tiny_vit_21m.pth",
        "frozen": ["patch_embed", "stages.0", "stages.1", "stages.2.blocks.0", "stages.2.blocks.1", "stages.2.blocks.2"],
        "cam": None,  # class-activation maps of this hybrid transformer are unreliable
    },
    # Extra options for GPU training. timm downloads these from Hugging Face.
    "dinov3_vits16": {"timm": "vit_small_patch16_dinov3.lvd1689m", "title": "DINOv3 ViT-S/16", "url": None,
                      "file": None, "frozen": ["patch_embed"], "cam": None},
    "convnextv2_tiny": {"timm": "convnextv2_tiny.fcmae_ft_in22k_in1k_384", "title": "ConvNeXt V2-Tiny", "url": None,
                        "file": None, "frozen": ["stem", "stages.0", "stages.1"], "cam": "stages.3"},
}
CORE = ["resnet50", "efficientnetv2_s", "tinyvit_21m"]


def _convert_tinyvit(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        if "attention_bias_idxs" in k:
            continue
        k = k.replace("layers.", "stages.")
        k = k.replace("patch_embed.seq.0.", "patch_embed.conv1.").replace("patch_embed.seq.2.", "patch_embed.conv2.")
        for i in "0123":  # down-sampling sits at the end of a stage originally, at the start of the next in timm
            if k.startswith(f"stages.{i}.downsample."):
                k = k.replace(f"stages.{i}.", f"stages.{int(i) + 1}.", 1)
                break
        k = k.replace(".c.weight", ".conv.weight").replace("norm_head.", "head.norm.")
        if k in ("head.weight", "head.bias"):
            k = "head.fc." + k.split(".")[1]
        out[k] = v
    return out


def load_pretrained(key: str, weights_dir: Path) -> nn.Module:
    spec = SPECS[key]
    if spec["file"] is None:
        return timm.create_model(spec["timm"], pretrained=True)
    path = Path(weights_dir) / spec["file"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(spec["url"], str(path))
    model = timm.create_model(spec["timm"], pretrained=False, num_classes=1000)
    # weights_only=False is needed for the two pre-1.6 archives. They come from the official timm release.
    sd = torch.load(path, map_location="cpu", weights_only=(key == "tinyvit_21m"))
    sd = sd.get("model", sd)
    if key == "tinyvit_21m":
        sd = _convert_tinyvit(sd)
    model.load_state_dict(sd, strict=True)
    return model


def build(key: str, num_classes: int, weights_dir: Path | None = None, drop: float = 0.3) -> nn.Module:
    """ImageNet-initialised model when ``weights_dir`` is given, otherwise an empty one for a checkpoint."""
    model = load_pretrained(key, weights_dir) if weights_dir else timm.create_model(SPECS[key]["timm"].split(".")[0], pretrained=False)
    model.reset_classifier(num_classes)
    if hasattr(model, "drop_rate"):
        model.drop_rate = drop
    return model


def freeze(model: nn.Module, key: str) -> list[nn.Module]:
    frozen = []
    for name in SPECS[key]["frozen"]:
        mod = model.get_submodule(name)
        for p in mod.parameters():
            p.requires_grad = False
        frozen.append(mod)
    return frozen


def head_parameters(model: nn.Module) -> list[nn.Parameter]:
    clf = model.get_classifier()
    return list(clf.parameters())
