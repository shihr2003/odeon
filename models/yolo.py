"""
YOLO model wrapper
Author: Casey Shi
Date: Mar 23, 2026
"""

from typing import List
from pathlib import Path
from ultralytics import YOLO


YOLO_VARIANTS: dict[str, str] = {
    "yolo11n": "yolo11n",
    "yolo11s": "yolo11s",
    "yolo11m": "yolo11m",
    "yolo11l": "yolo11l",
    "yolo11x": "yolo11x",
}


def get_available_variants() -> List[str]:
    """Returns a list of supported YOLO variant names."""
    return list(YOLO_VARIANTS.keys())


def load_yolo_model(variant: str, pretrained: bool = True,
                    checkpoint: str = None) -> YOLO:
    """
    Loads an Ultralytics YOLO model by variant string (e.g., "yolo11m").
    If `checkpoint` is given, the model is warm-started from that .pt file
    (its architecture + weights) to continue a failed/interrupted run, ignoring
    the variant defaults. Otherwise, if pretrained is True, downloads COCO
    weights; else loads architecture only.
    """
    if variant not in YOLO_VARIANTS:
        raise ValueError(
            f"Unknown YOLO variant '{variant}'. "
            f"Available: {get_available_variants()}"
        )

    if checkpoint:
        ckpt = Path(checkpoint).expanduser()
        if not ckpt.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {ckpt}")
        return YOLO(str(ckpt))

    base = YOLO_VARIANTS[variant]
    model_string = f"{base}.pt" if pretrained else f"{base}.yaml"
    return YOLO(model_string)