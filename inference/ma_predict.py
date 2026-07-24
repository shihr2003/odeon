"""
Multi-attribute (MA) inference: classify cropped feature chips.

Reads a folder of crops (from OD's detection-crop export, or hand-prepared),
runs the trained MA classifier, and writes ma_predictions.csv. When the folder
also holds a crops_index.csv (written by export_detection_crops), the attribute
classifications are merged back into a geo-referenced detections GeoJSON.

Author: Casey H. Shi
Date: July 24, 2026
"""

import csv
from pathlib import Path

import cv2
import numpy as np
import torch

from config import MAInferenceConfig
from models.ma_classifier import load_ma_model, IMAGENET_MEAN, IMAGENET_STD
from inference.predict import CROPS_INDEX_NAME

MA_PREDICTIONS_NAME = "ma_predictions.csv"


def load_ma_bundle(weights_path: Path, device: torch.device):
    """Load an ma_best.pt bundle. Returns (model in eval mode, bundle dict)."""
    bundle = torch.load(str(weights_path), map_location=device)
    if bundle.get("model_type") != "ma_classifier":
        raise ValueError(
            f"{weights_path} is not an MA classifier bundle "
            f"(model_type={bundle.get('model_type')!r})."
        )
    model = load_ma_model(bundle["backbone"], len(bundle["attribute_names"]),
                          pretrained=False)
    model.load_state_dict(bundle["state_dict"])
    model.to(device).eval()
    return model, bundle


def _crop_tensor(img_path: Path, img_size: int) -> torch.Tensor | None:
    """Read a crop PNG -> ImageNet-normalized FloatTensor [3, S, S], or None."""
    image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (tensor - mean) / std


@torch.no_grad()
def classify_crops(crops_dir: Path,
                   weights_path: Path,
                   ma_inf_cfg: MAInferenceConfig,
                   device: torch.device,
                   ) -> tuple[Path, dict[str, dict[str, float]], list[str]]:
    """
    Classify every top-level PNG in crops_dir with the MA model.
    Writes ma_predictions.csv (per-attribute probability + 0/1 decision at
    ma_inf_cfg.decision_threshold) into crops_dir.
    Returns (csv_path, {crop_file: {attribute: probability}}, attribute_names).
    """
    crops_dir = Path(crops_dir)
    model, bundle = load_ma_bundle(weights_path, device)
    attribute_names = bundle["attribute_names"]
    img_size = bundle.get("img_size", 224)

    crop_paths = sorted(p for p in crops_dir.glob("*.png"))
    if not crop_paths:
        raise FileNotFoundError(f"No .png crops found in {crops_dir}")

    results: dict[str, dict[str, float]] = {}
    batch_paths: list[Path] = []
    batch_tensors: list[torch.Tensor] = []

    def _flush():
        if not batch_tensors:
            return
        logits = model(torch.stack(batch_tensors).to(device))
        probs = torch.sigmoid(logits).cpu().numpy()
        for path, row in zip(batch_paths, probs):
            results[path.name] = {
                name: float(p) for name, p in zip(attribute_names, row)
            }
        batch_paths.clear()
        batch_tensors.clear()

    for crop_path in crop_paths:
        tensor = _crop_tensor(crop_path, img_size)
        if tensor is None:
            print(f"  [warn] unreadable crop skipped: {crop_path.name}")
            continue
        batch_paths.append(crop_path)
        batch_tensors.append(tensor)
        if len(batch_tensors) >= max(ma_inf_cfg.batch_size, 1):
            _flush()
    _flush()

    csv_path = crops_dir / MA_PREDICTIONS_NAME
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["crop_file"]
                        + [f"{n}_prob" for n in attribute_names]
                        + list(attribute_names))
        for name in sorted(results):
            probs = results[name]
            writer.writerow(
                [name]
                + [f"{probs[n]:.4f}" for n in attribute_names]
                + [int(probs[n] >= ma_inf_cfg.decision_threshold)
                   for n in attribute_names])

    return csv_path, results, attribute_names


def merge_attributes_to_geojson(crops_dir: Path,
                                results: dict[str, dict[str, float]],
                                out_path: Path = None):
    """
    Join classified crops with the crops_index.csv geo metadata and write a
    detections GeoJSON that carries class, confidence and attr_* columns.
    Returns the GeoJSON path, or None when crops_dir has no index file.
    """
    import geopandas as gpd
    from shapely.geometry import box

    crops_dir = Path(crops_dir)
    index_path = crops_dir / CROPS_INDEX_NAME
    if not index_path.exists():
        return None

    records = []
    crs_epsg = None
    with open(index_path, newline="") as f:
        for row in csv.DictReader(f):
            probs = results.get(row["crop_file"])
            if probs is None:
                continue
            crs_epsg = int(row["crs_epsg"])
            record = {
                "crop_file": row["crop_file"],
                "source_image": row["source_image"],
                "pred_id": int(row["pred_id"]),
                "class_id": int(row["class_id"]),
                "class_name": row["class_name"],
                "confidence": float(row["confidence"]),
                "geometry": box(float(row["minx"]), float(row["miny"]),
                                float(row["maxx"]), float(row["maxy"])),
            }
            for name, prob in probs.items():
                record[f"attr_{name}"] = round(prob, 4)
            records.append(record)

    if not records:
        return None

    out_path = Path(out_path) if out_path else crops_dir / "ma_predictions.geojson"
    gdf = gpd.GeoDataFrame(records, crs=f"EPSG:{crs_epsg}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(out_path, driver="GeoJSON")
    return out_path
