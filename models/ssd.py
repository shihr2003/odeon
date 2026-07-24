"""
SSD wrapper with torchvision
Author: Casey H. Shi
Date: July 24, 2026
"""
from typing import Callable, List

from torch import nn
from torch.nn import Module
from torchvision.models.detection import ssd300_vgg16, ssdlite320_mobilenet_v3_large
from torchvision.models.detection import _utils as det_utils
from torchvision.models.detection.ssd import SSDClassificationHead
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead

# Maps a variant name -> its torchvision constructor.
SSD_VARIANTS: dict[str, Callable[..., Module]] = {
    "ssd300_vgg16": ssd300_vgg16,
    "ssdlite320_mobilenet_v3_large": ssdlite320_mobilenet_v3_large,
}

# Input size each variant's transform resizes to (needed to probe head channels).
SSD_INPUT_SIZES: dict[str, int] = {
    "ssd300_vgg16": 300,
    "ssdlite320_mobilenet_v3_large": 320,
}

def get_available_variants() -> List[str]:
    """Returns a list of supported SSD variant names."""
    return list(SSD_VARIANTS.keys())

def load_ssd_model(variant: str, num_classes: int, pretrained: bool = True) -> Module:
    """
    Input: variant name, number of classes (including background), pretrained flag.
    Output: a (torch.nn.)Model ready to train.
    """
    if variant not in SSD_VARIANTS:
        raise ValueError(
            f"Unknown SSD variant '{variant}'. "
            f"Available: {get_available_variants()}"
        )

    builder = SSD_VARIANTS[variant]
    if pretrained:
        model = builder(weights="DEFAULT")
    else:
        model = builder(weights=None, weights_backbone="DEFAULT")

    # Replace the pre-trained head with a new one that is suitable for our data
    size = SSD_INPUT_SIZES[variant]
    in_channels = det_utils.retrieve_out_channels(model.backbone, (size, size))
    num_anchors = model.anchor_generator.num_anchors_per_location()
    if variant == "ssdlite320_mobilenet_v3_large":
        # SSDLite uses depthwise-separable heads with BatchNorm
        from functools import partial
        norm_layer = partial(nn.BatchNorm2d, eps=0.001, momentum=0.03)
        model.head.classification_head = SSDLiteClassificationHead(
            in_channels, num_anchors, num_classes, norm_layer)
    else:
        model.head.classification_head = SSDClassificationHead(
            in_channels, num_anchors, num_classes)

    return model

# models/ssd.py testing
if __name__ == "__main__":
    print("Available variants:", get_available_variants())

    num_classes_test = 4  # 3 foreground classes + background
    for variant_test in get_available_variants():
        model_test = SSD_VARIANTS[variant_test](weights=None, weights_backbone=None)
        size_test = SSD_INPUT_SIZES[variant_test]
        in_ch_test = det_utils.retrieve_out_channels(model_test.backbone, (size_test, size_test))
        anchors_test = model_test.anchor_generator.num_anchors_per_location()
        if variant_test == "ssdlite320_mobilenet_v3_large":
            from functools import partial
            norm_test = partial(nn.BatchNorm2d, eps=0.001, momentum=0.03)
            model_test.head.classification_head = SSDLiteClassificationHead(
                in_ch_test, anchors_test, num_classes_test, norm_test)
        else:
            model_test.head.classification_head = SSDClassificationHead(
                in_ch_test, anchors_test, num_classes_test)
        print(f"Model: {model_test.__class__.__name__} ({variant_test})")
        print(f"  Head channels: {in_ch_test}, anchors/location: {anchors_test}")
