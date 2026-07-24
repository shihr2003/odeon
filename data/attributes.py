"""
Multi-attribute (MA) stage data handling.

Builds feature-crop datasets from a prepared directory's manifest (crops of
labeled features, with context margin, for multi-label attribute training),
and provides the annotation-template workflow for datasets whose GeoJSON did
not carry attribute columns: export a metadata-rich CSV + crop thumbnails,
let the archaeologist fill it in offline (Excel/QGIS), and import it back.

Author: Casey H. Shi
Date: July 24, 2026
"""

import csv

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from config import *
from data_io.vector import _attribute_value
from models.ma_classifier import IMAGENET_MEAN, IMAGENET_STD

# Fixed metadata columns of ma_annotations.csv; every other column is an attribute.
TEMPLATE_METADATA_COLUMNS = [
    "feature_id", "chip_id", "class_id", "class_name", "source_image",
    "crs_epsg", "center_x", "center_y", "minx", "miny", "maxx", "maxy",
    "crop_path",
]


def crop_feature(image_hwc: np.ndarray,
                 bbox_norm: tuple[float, float, float, float],
                 margin: float) -> np.ndarray:
    """
    Crop a normalized (xc, yc, w, h) bbox out of an (H, W, C) image, adding
    `margin` (fraction of the bbox size, per side) of surrounding context.
    Clamped to the image; always at least 2x2 px.
    """
    height, width = image_hwc.shape[:2]
    xc, yc, w, h = bbox_norm
    px_w = max(w * width, 2.0)
    px_h = max(h * height, 2.0)
    pad_x = margin * px_w
    pad_y = margin * px_h

    x0 = int(round(xc * width - px_w / 2.0 - pad_x))
    x1 = int(round(xc * width + px_w / 2.0 + pad_x))
    y0 = int(round(yc * height - px_h / 2.0 - pad_y))
    y1 = int(round(yc * height + px_h / 2.0 + pad_y))

    x0 = max(0, min(width - 2, x0))
    y0 = max(0, min(height - 2, y0))
    x1 = max(x0 + 2, min(width, x1))
    y1 = max(y0 + 2, min(height, y1))
    return image_hwc[y0:y1, x0:x1]


def bbox_norm_to_geo(bounds: tuple[float, float, float, float],
                     bbox_norm: tuple[float, float, float, float]
                     ) -> tuple[float, float, float, float]:
    """
    Convert a chip-normalized (xc, yc, w, h) bbox to geographic
    (minx, miny, maxx, maxy) using the chip's geo bounds (pixel y runs down).
    """
    minx, miny, maxx, maxy = bounds
    span_x = maxx - minx
    span_y = maxy - miny
    xc, yc, w, h = bbox_norm
    center_x = minx + xc * span_x
    center_y = maxy - yc * span_y
    half_w = (w * span_x) / 2.0
    half_h = (h * span_y) / 2.0
    return (center_x - half_w, center_y - half_h, center_x + half_w, center_y + half_h)


def _read_chip_rgb(img_path: Path) -> Optional[np.ndarray]:
    """Read a chip PNG as (H, W, 3) RGB, or None if unreadable."""
    image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class FeatureCropDataset(Dataset):
    """
    Feature crops + attribute targets for MA training, built from a prepared
    directory's manifest.

    __getitem__ returns:
        crop:   FloatTensor [3, img_size, img_size], ImageNet-normalized
        target: FloatTensor [n_attributes]  (1/0; 0 where unlabeled)
        mask:   FloatTensor [n_attributes]  (1 where labeled, 0 where unlabeled)
    Samples whose feature has no labeled attribute at all are skipped.
    """

    def __init__(self,
                 prepared_dir: Path,
                 manifest: dict,
                 split: str,
                 ma_cfg: MATrainConfig,
                 training: bool = False):
        self.prepared_dir = Path(prepared_dir)
        self.attribute_names = list(manifest["attributes"])
        self.ma_cfg = ma_cfg
        self.training = training
        self.samples: list[tuple[Path, tuple, np.ndarray, np.ndarray]] = []

        features = manifest["features"]
        for record in manifest["chips"]:
            if record["split"] != split or record["kind"] != "pos":
                continue
            if record["augmented_from"] and not (training and ma_cfg.use_augmented_chips):
                continue
            img_path = self.prepared_dir / split / "images" / f"{record['chip_id']}.png"
            if not img_path.exists():
                continue
            for box in record["boxes"]:
                feature = features.get(str(box["feature_id"]))
                if feature is None:
                    continue
                target = np.zeros(len(self.attribute_names), dtype=np.float32)
                mask = np.zeros(len(self.attribute_names), dtype=np.float32)
                for i, name in enumerate(self.attribute_names):
                    value = feature["attributes"].get(name)
                    if value is not None:
                        target[i] = float(value)
                        mask[i] = 1.0
                if mask.sum() == 0:
                    continue                        # fully unlabeled -> nothing to learn
                self.samples.append((img_path, tuple(box["bbox"]), target, mask))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, bbox, target, mask = self.samples[idx]
        image = _read_chip_rgb(img_path)
        crop = crop_feature(image, bbox, self.ma_cfg.crop_margin)
        crop = cv2.resize(crop, (self.ma_cfg.img_size, self.ma_cfg.img_size),
                          interpolation=cv2.INTER_LINEAR)

        # Light on-the-fly augmentation (train only)
        if self.training and self.ma_cfg.flip_augment:
            if np.random.rand() < 0.5:
                crop = np.ascontiguousarray(crop[:, ::-1])
            if np.random.rand() < 0.5:
                crop = np.ascontiguousarray(crop[::-1])

        tensor = torch.from_numpy(crop).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        tensor = (tensor - mean) / std

        return tensor, torch.from_numpy(target), torch.from_numpy(mask)


def export_annotation_template(prepared_dir: Path,
                               manifest: dict,
                               attribute_names: list[str],
                               crop_margin: float = 0.5,
                               ) -> tuple[Path, int]:
    """
    Write ma_annotations.csv (one row per labeled feature, full metadata +
    empty/prefilled attribute columns) and a crop thumbnail per feature into
    <prepared_dir>/ma_annotation/. Returns (csv_path, n_features).

    The archaeologist fills the attribute cells (1/0, yes/no; blank = unknown)
    and re-imports the CSV with import_annotation_csv().
    """
    prepared_dir = Path(prepared_dir)
    out_dir = prepared_dir / "ma_annotation"
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "ma_annotations.csv"

    class_names = {c["class_id"]: c["class_name"] for c in manifest["classes"]}
    features = manifest["features"]

    # One representative (original, non-augmented) chip crop per feature
    rows = []
    seen: set[int] = set()
    for record in manifest["chips"]:
        if record["kind"] != "pos" or record["augmented_from"]:
            continue
        img_path = prepared_dir / record["split"] / "images" / f"{record['chip_id']}.png"
        image = None
        for box in record["boxes"]:
            feature_id = int(box["feature_id"])
            if feature_id < 0 or feature_id in seen:
                continue
            if image is None:
                image = _read_chip_rgb(img_path)
                if image is None:
                    break
            seen.add(feature_id)

            crop = crop_feature(image, tuple(box["bbox"]), crop_margin)
            crop_path = crops_dir / f"feature_{feature_id:05d}.png"
            cv2.imwrite(str(crop_path), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))

            if record["bounds"]:
                fminx, fminy, fmaxx, fmaxy = bbox_norm_to_geo(record["bounds"], box["bbox"])
                center = ((fminx + fmaxx) / 2.0, (fminy + fmaxy) / 2.0)
            else:
                fminx = fminy = fmaxx = fmaxy = ""
                center = ("", "")

            existing = features.get(str(feature_id), {}).get("attributes", {})
            row = {
                "feature_id": feature_id,
                "chip_id": record["chip_id"],
                "class_id": box["class_id"],
                "class_name": class_names.get(box["class_id"], str(box["class_id"])),
                "source_image": record["source_image"],
                "crs_epsg": record["crs_epsg"],
                "center_x": center[0],
                "center_y": center[1],
                "minx": fminx, "miny": fminy, "maxx": fmaxx, "maxy": fmaxy,
                "crop_path": str(crop_path.relative_to(out_dir)),
            }
            for name in attribute_names:
                value = existing.get(name)
                row[name] = "" if value is None else value
            rows.append(row)

    rows.sort(key=lambda r: r["feature_id"])
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TEMPLATE_METADATA_COLUMNS + list(attribute_names))
        writer.writeheader()
        writer.writerows(rows)

    return csv_path, len(rows)


def import_annotation_csv(manifest: dict, csv_path: Path) -> tuple[list[str], int]:
    """
    Merge a filled ma_annotations.csv back into the manifest (in-place).
    Every column that is not template metadata counts as an attribute; cell
    values are parsed as 1/0 (blank = unlabeled). Updates manifest["attributes"]
    to the CSV's attribute columns (order preserved).
    Returns (attribute_names, n_labeled_cells). Caller re-writes the manifest.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Annotation CSV not found: {csv_path}")

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        attribute_names = [c for c in columns if c not in TEMPLATE_METADATA_COLUMNS]
        if not attribute_names:
            raise ValueError(
                f"No attribute columns found in {csv_path}. Add one column per "
                f"attribute (e.g. 'architecture') next to the metadata columns."
            )

        n_labeled = 0
        for row in reader:
            try:
                feature_id = int(row["feature_id"])
            except (KeyError, TypeError, ValueError):
                continue
            values = {}
            for name in attribute_names:
                value = _attribute_value(row.get(name))
                values[name] = value
                if value is not None:
                    n_labeled += 1
            feature = manifest["features"].setdefault(
                str(feature_id), {"class_id": -1, "attributes": {}})
            feature["attributes"].update(values)

    manifest["attributes"] = attribute_names
    return attribute_names, n_labeled
