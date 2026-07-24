"""
Multi-attribute (MA) classifier wrapper with torchvision.
One shared multi-label model classifies attributes (architecture, erosion
gullies, truncation, holloways, ...) on crops of detected/labeled features.

Author: Casey H. Shi
Date: July 24, 2026
"""
from typing import Callable, List

from torch import nn
from torch.nn import Module
from torchvision.models import resnet18, resnet50, convnext_tiny

# Maps a backbone name -> its torchvision constructor.
MA_BACKBONES: dict[str, Callable[..., Module]] = {
    "resnet50": resnet50,
    "resnet18": resnet18,
    "convnext_tiny": convnext_tiny,
}

# ImageNet normalization used by all pretrained backbones above.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_available_backbones() -> List[str]:
    """Returns a list of supported MA backbone names."""
    return list(MA_BACKBONES.keys())


def load_ma_model(backbone: str, n_attributes: int, pretrained: bool = True) -> Module:
    """
    Input: backbone name, number of attributes, pretrained flag.
    Output: a model whose final layer emits one logit per attribute
    (multi-label: use sigmoid + BCEWithLogitsLoss, not softmax).
    """
    if backbone not in MA_BACKBONES:
        raise ValueError(
            f"Unknown MA backbone '{backbone}'. "
            f"Available: {get_available_backbones()}"
        )
    if n_attributes < 1:
        raise ValueError("n_attributes must be >= 1")

    builder = MA_BACKBONES[backbone]
    model = builder(weights="DEFAULT" if pretrained else None)

    # Replace the classification layer with an n_attributes head
    if backbone.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, n_attributes)
    else:                                   # convnext: classifier = [norm, flatten, linear]
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, n_attributes)

    return model

# models/ma_classifier.py testing
if __name__ == "__main__":
    import torch

    print("Available backbones:", get_available_backbones())
    n_attributes_test = 5
    for backbone_test in get_available_backbones():
        model_test = load_ma_model(backbone_test, n_attributes_test, pretrained=False)
        out = model_test(torch.zeros(2, 3, 224, 224))
        print(f"{backbone_test}: output shape {tuple(out.shape)} "
              f"(should be (2, {n_attributes_test}))")
