"""
RT-DETR model wrapper
Author: Casey Shi
"""

from typing import List
from ultralytics import RTDETR


RTDETR_VARIANTS: dict[str, str] = {
    "rtdetr-l": "rtdetr-l",
    "rtdetr-x": "rtdetr-x",
    "rtdetr-resnet50": "rtdetr-resnet50",
    "rtdetr-resnet101": "rtdetr-resnet101",
}


def get_available_variants() -> List[str]:
    """Returns a list of supported RT-DETR variant names."""
    return list(RTDETR_VARIANTS.keys())


def load_rtdetr_model(variant: str, pretrained: bool = True) -> RTDETR:
    """
    Loads an Ultralytics RT-DETR model by variant string (e.g., "rtdetr-l").
    If pretrained is True, downloads COCO weights; otherwise loads architecture only.
    """
    if variant not in RTDETR_VARIANTS:
        raise ValueError(
            f"Unknown RT-DETR variant '{variant}'. "
            f"Available: {get_available_variants()}"
        )

    base = RTDETR_VARIANTS[variant]
    model_string = f"{base}.pt" if pretrained else f"{base}.yaml"
    return RTDETR(model_string)
