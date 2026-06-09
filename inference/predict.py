"""
Sliding-window (batch) inference.
Author: Casey Shi
Date: Mar 24, 2026
"""

from pathlib import Path
import numpy as np
import rasterio
import torch
from ultralytics import YOLO
from typing import Callable, Optional
from rasterio.windows import Window

from config import ImageMeta, InferenceConfig, PredictionResult
from utils.geo import normalize_to_rgb
from tiling.checks import compute_nodata_fraction


# Helper functions
def generate_tile_grid(image_meta: ImageMeta,
                       chip_size: int = 512,
                       overlap: float = 0.1) -> list[Window]:
    """
    Computes a grid of overlapping tile windows covering the entire image.
    """
    stride = int(chip_size * (1 - overlap))
    windows = []

    for row_off in range(0, image_meta.height, stride):
        for col_off in range(0, image_meta.width, stride):
            windows.append(Window(col_off, row_off, chip_size, chip_size))

    return windows


def prepare_tile_batch(image_meta: ImageMeta,
                       windows: list[Window],
                       no_data_value: int = 0
                       ) -> tuple[torch.Tensor, list[Window]]:
    """
    Read multiple tile windows, normalize, stack into a (B, 3, H, W) tensor.
    Discards tiles that exceed 80% nodata.
    Returns (tensor_batch, valid_windows) so the caller knows which windows survived.
    """
    tiles = []
    valid_windows = []

    with rasterio.open(image_meta.path) as src:
        for window in windows:
            chip_array = src.read(window=window, boundless=True, fill_value=no_data_value)

            if compute_nodata_fraction(chip_array, no_data_value) > 0.8:
                continue

            chip_array = normalize_to_rgb(chip_array)             # (3, H, W)

            if chip_array.dtype != np.uint8:
                chip_array = chip_array.astype(np.uint8)

            tiles.append(torch.from_numpy(chip_array).float())
            valid_windows.append(window)

    if not tiles:
        return torch.empty(0, 3, 0, 0), []

    return torch.stack(tiles), valid_windows

def progress_bar(done, total):
    pct = done / total if total else 1.0
    filled = int(30 * pct)
    bar = "█" * filled + "░" * (30 - filled)
    print(f"\r  Predicting: |{bar}| {done}/{total} tiles ({pct:.0%})", end="", flush=True)
    if done == total:
        print()

# Core pipeline
def predict_tiles(weights_path: Path,
                  image_meta: ImageMeta,
                  inf_cfg: InferenceConfig,
                  device: torch.device,
                  progress_callback: Optional[Callable] = progress_bar,
                  model_type: str = "yolo"
                  ) -> list[tuple[PredictionResult, Window]]:
    """
    Slide over image in tiles and batch-predict with selected model.
    Outputs: raw detections with source rasterio window (pixel-level bboxes).

    Calls progress_callback(current_tile, total_tiles) for progress display.
    Uses GPU batching if available: loads batch_size tiles into a tensor batch, run model, collect results.
    """
    all_windows = generate_tile_grid(image_meta, inf_cfg.tile_size, inf_cfg.overlap)
    total_tiles = len(all_windows)

    results_out: list[tuple[PredictionResult, Window]] = []
    pred_counter = 0
    tiles_done = 0

    # Supported model types:
    frcnn_names = None                  # set only for torchvision detectors
    if model_type.lower() == "yolo":
        model = YOLO(str(weights_path))
    elif model_type.lower() == "rtdetr":
        from ultralytics import RTDETR
        model = RTDETR(str(weights_path))
    elif model_type.lower() == "frcnn":
        from models.frcnn import load_frcnn_model
        bundle = torch.load(str(weights_path), map_location=device)
        model = load_frcnn_model(bundle["variant"], bundle["num_classes"], pretrained=False)
        model.load_state_dict(bundle["state_dict"])
        model.to(device).eval()
        frcnn_names = bundle["class_names"]            # {label:int -> name}
    else:
        print("Unknown model type:", model_type)
        return results_out

    for batch_start in range(0, total_tiles, inf_cfg.batch_size):
        batch_windows = all_windows[batch_start:batch_start + inf_cfg.batch_size]
        batch_tensor, valid_windows = prepare_tile_batch(image_meta, batch_windows, image_meta.nodata_value or 0)

        if len(valid_windows) == 0:
            tiles_done += len(batch_windows)
            if progress_callback:
                progress_callback(tiles_done, total_tiles)
            continue

        # torchvision detector branch (Faster R-CNN): expects a list of
        # [3, H, W] float tensors in [0, 1]; returns {boxes, labels, scores} per tile.
        if frcnn_names is not None:
            tensors = [(batch_tensor[i] / 255.0).to(device)
                       for i in range(batch_tensor.shape[0])]
            with torch.no_grad():
                outputs = model(tensors)

            for output, window in zip(outputs, valid_windows):
                boxes = output["boxes"].cpu()
                labels = output["labels"].cpu()
                scores = output["scores"].cpu()
                for box, label, score in zip(boxes, labels, scores):
                    if float(score) < inf_cfg.confidence_threshold:
                        continue
                    lab = int(label)
                    results_out.append((
                        PredictionResult(
                            pred_id=pred_counter,
                            class_id=lab - 1,                  # undo background offset
                            class_name=frcnn_names.get(lab, str(lab)),
                            confidence=float(score),
                            bbox_geo=tuple(box.tolist()),      # pixel coords; geo in postprocess
                        ),
                        window,
                    ))
                    pred_counter += 1

            tiles_done += len(batch_windows)
            if progress_callback:
                progress_callback(tiles_done, total_tiles)
            continue

        # Convert tensor (B, 3, H, W) -> list of numpy (H, W, 3) uint8 for YOLO
        images_np = [batch_tensor[i].permute(1, 2, 0).to(torch.uint8).numpy()
                     for i in range(batch_tensor.shape[0])]

        yolo_results = model.predict(
            source=images_np,
            conf=inf_cfg.confidence_threshold,
            iou=inf_cfg.nms_iou_threshold,
            device=str(device),
            verbose=False,
        )

        for result, window in zip(yolo_results, valid_windows):
            boxes = result.boxes
            for j in range(len(boxes)):
                xyxy = boxes.xyxy[j].cpu().tolist()
                results_out.append((
                    PredictionResult(
                        pred_id=pred_counter,
                        class_id=int(boxes.cls[j].item()),
                        class_name=model.names[int(boxes.cls[j].item())],
                        confidence=float(boxes.conf[j].item()),
                        bbox_geo=tuple(xyxy),           # pixel coords; converted to geo in postprocess
                    ),
                    window,
                ))
                pred_counter += 1

        tiles_done += len(batch_windows)
        if progress_callback:
            progress_callback(tiles_done, total_tiles)

    return results_out