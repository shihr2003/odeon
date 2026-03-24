"""
Post-processing procedures: confidence filter, merge, and NMS.
Author: Casey Shi
Date: Mar 24, 2026
"""

import torch
import torchvision
import rasterio
from config import PredictionResult, ImageMeta
from rasterio.windows import Window


def filter_by_confidence(predictions: list[PredictionResult],
                         threshold: float = 0.5) -> list[PredictionResult]:
    """Drop predictions with confidence below threshold."""
    return [p for p in predictions if p.confidence >= threshold]


def merge_chip_predictions(chip_predictions: list[tuple[PredictionResult, Window]],
                           image_meta: ImageMeta) -> list[PredictionResult]:
    """Convert per-chip pixel bounding box predictions to merged, full-image geo-coordinates."""
    merged = []

    with rasterio.open(image_meta.path) as src:
        for idx, (pred, window) in enumerate(chip_predictions):
            win_tf = src.window_transform(window)
            px_xmin, px_ymin, px_xmax, px_ymax = pred.bbox_geo

            geo_x0, geo_y0 = win_tf * (px_xmin, px_ymin)
            geo_x1, geo_y1 = win_tf * (px_xmax, px_ymax)

            merged.append(PredictionResult(
                pred_id=idx,
                class_id=pred.class_id,
                class_name=pred.class_name,
                confidence=pred.confidence,
                bbox_geo=(
                    min(geo_x0, geo_x1),
                    min(geo_y0, geo_y1),
                    max(geo_x0, geo_x1),
                    max(geo_y0, geo_y1),
                ),
            ))

    return merged


def apply_nms(predictions: list[PredictionResult],
              iou_threshold: float = 0.5) -> list[PredictionResult]:
    """Apply non-maximum suppression across all merged predictions using torchvision.ops.nms on GPU (if available)."""
    if not predictions:
        return []

    # Group by class for per-class NMS
    by_class: dict[int, list[PredictionResult]] = {}
    for pred in predictions:
        by_class.setdefault(pred.class_id, []).append(pred)

    kept = []
    for class_preds in by_class.values():
        boxes = torch.tensor([p.bbox_geo for p in class_preds], dtype=torch.float32)
        scores = torch.tensor([p.confidence for p in class_preds], dtype=torch.float32)

        keep_indices = torchvision.ops.nms(boxes, scores, iou_threshold)

        for i in keep_indices.tolist():
            kept.append(class_preds[i])

    # Re-number pred_id sequentially
    for idx, pred in enumerate(kept):
        pred.pred_id = idx

    return kept
