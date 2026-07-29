"""
Faster R-CNN wrapper with torchvision
Author: Casey H. Shi
Date: June 8, 2026
"""
from pathlib import Path
from typing import Callable, List

import torch
from torch.nn import Module
from torchvision.models.detection import *
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

# Maps a variant name -> its torchvision constructor.
FRCNN_VARIANTS: dict[str, Callable[..., Module]] = {
    "fasterrcnn_resnet50_fpn": fasterrcnn_resnet50_fpn,
    "fasterrcnn_resnet50_fpn_v2": fasterrcnn_resnet50_fpn_v2,
    "fasterrcnn_mobilenet_v3_large_fpn": fasterrcnn_mobilenet_v3_large_fpn,
    "fasterrcnn_mobilenet_v3_large_320_fpn": fasterrcnn_mobilenet_v3_large_320_fpn,
}

def get_available_variants() -> List[str]:
    """Returns a list of supported F-RCNN variant names."""
    return list(FRCNN_VARIANTS.keys())

def _extract_state_dict(checkpoint) -> dict:
    """Pull the tensor dict out of the many checkpoint layouts in the wild."""
    if not isinstance(checkpoint, dict):
        return {}
    for key in ("state_dict", "model", "model_state", "backbone", "encoder"):
        inner = checkpoint.get(key)
        if isinstance(inner, dict):
            return inner
    return checkpoint


def load_pretrained_backbone(model: Module, ckpt_path: str) -> tuple[int, int]:
    """
    Overwrite a torchvision detector's ResNet feature extractor (backbone.body)
    with weights from an external checkpoint (ImageNet, Satlas-S2, RSP/MillionAID,
    or a CORONA-SSL run). The FPN neck and detection head are left as-is.

    Keys are stripped of common wrapper prefixes (module./backbone./encoder./…)
    and matched to the backbone by name AND shape, so mismatched tensors (fc
    heads, projection layers) are skipped. Returns (loaded, total) and prints a
    report — a 0/total result means the checkpoint architecture didn't match.
    """
    try:                                # prefer the safe (tensors-only) load path
        checkpoint = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    except Exception:                   # config-wrapped checkpoints need full unpickling
        checkpoint = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state = _extract_state_dict(checkpoint)
    body = model.backbone.body
    target = body.state_dict()

    prefixes = ("module.", "backbone.", "encoder.", "model.", "body.",
                "resnet.", "network.", "features.", "0.")
    remapped = {}
    for raw_key, tensor in state.items():
        key = raw_key
        changed = True
        while changed:                      # peel nested wrappers, e.g. module.backbone.
            changed = False
            for prefix in prefixes:
                if key.startswith(prefix):
                    key = key[len(prefix):]
                    changed = True
        if key in target and hasattr(tensor, "shape") and target[key].shape == tensor.shape:
            remapped[key] = tensor

    body.load_state_dict(remapped, strict=False)
    loaded, total = len(remapped), len(target)
    print(f"  backbone init: loaded {loaded}/{total} tensors from "
          f"{Path(ckpt_path).name}"
          + ("" if loaded else "  [warn] no tensors matched — check the "
                               "checkpoint's architecture/key names"))
    return loaded, total


def load_frcnn_model(variant: str, num_classes: int, pretrained: bool = True,
                     backbone_weights: str = None) -> Module:
    """
    Input: variant name, number of classes (including background), pretrained flag,
    and an optional custom backbone checkpoint.
    Output: a (torch.nn.)Model ready to train.

    When `backbone_weights` is given, the model is built with a random FPN + head
    and an ImageNet backbone, then the backbone is overwritten with the custom
    weights — so the only pretrained part is the backbone (the controlled setup
    for comparing ImageNet vs Satlas vs RSP vs CORONA-SSL initialisations).
    """
    if variant not in FRCNN_VARIANTS:
        raise ValueError(
            f"Unknown Faster R-CNN variant '{variant}'. "
            f"Available: {get_available_variants()}"
        )

    builder = FRCNN_VARIANTS[variant]
    if backbone_weights:
        model = builder(weights=None, weights_backbone="DEFAULT")
    elif pretrained:
        model = builder(weights="DEFAULT")
    else:
        model = builder(weights=None, weights_backbone="DEFAULT")

    # Replace the pre-trained head with a new one that is suitable for our data
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    if backbone_weights:
        load_pretrained_backbone(model, backbone_weights)

    return model

# models/frcnn.py testing
if __name__ == "__main__":
    print("Available variants:", get_available_variants())

    num_classes_test = 4  # 3 foreground classes + background
    model_test = FRCNN_VARIANTS["fasterrcnn_resnet50_fpn"](
        weights=None, weights_backbone=None
    )
    in_feat_test = model_test.roi_heads.box_predictor.cls_score.in_features
    model_test.roi_heads.box_predictor = FastRCNNPredictor(in_feat_test, num_classes_test)
    out_features = model_test.roi_heads.box_predictor.cls_score.out_features

    print(f"Model: {model_test.__class__.__name__}")
    print(f"Classifier out_features (should == num_classes): {out_features}")