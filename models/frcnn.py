"""
Faster R-CNN wrapper with torchvision
Author: Casey H. Shi
Date: June 8, 2026
"""
from typing import Callable, List

from torch.nn import Module
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    fasterrcnn_resnet50_fpn_v2,
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_mobilenet_v3_large_320_fpn,
)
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

def load_frcnn_model(variant: str, num_classes: int, pretrained: bool = True) -> Module:
    """
    Input: variant name, number of classes (including background), pretrained flag.
    Output: a (torch.nn.)Model ready to train.
    """
    if variant not in FRCNN_VARIANTS:
        raise ValueError(
            f"Unknown Faster R-CNN variant '{variant}'. "
            f"Available: {get_available_variants()}"
        )

    builder = FRCNN_VARIANTS[variant]
    if pretrained:
        model = builder(weights="DEFAULT")
    else:
        model = builder(weights=None, weights_backbone="DEFAULT")

    # Replace the pre-trained head with a new one that is suitable for our data
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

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