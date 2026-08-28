"""
Persistent dataset manifest for prepared chip datasets.

The manifest (prepared/manifest.json) records everything needed to reuse a
prepared dataset without regenerating chips: classes, attribute names,
per-feature attribute values, the configs used, and one record per chip
(including per-box links back to the source GeoJSON feature). Box order in a
chip record matches the line order of its YOLO label file, so boxes, labels
and attributes stay aligned across the whole pipeline.

Author: Casey H. Shi
Date: July 24, 2026
"""

import json
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path

import geopandas as gpd

from config import Chip, PosChip, ClassDef
from data_io.vector import parse_feature_attributes

MANIFEST_NAME = "manifest.json"


def _jsonable(value):
    """Recursively convert configs/records into JSON-serializable values."""
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def chip_record(chip: Chip) -> dict:
    """One manifest record per chip. Box order matches the YOLO label file."""
    record = {
        "chip_id": chip.chip_id,
        "split": chip.data_split,
        "kind": "pos" if isinstance(chip, PosChip) else "neg",
        "source_image": str(chip.source_image),
        "crs_epsg": chip.crs_epsg,
        "bounds": list(chip.bounds) if chip.bounds else None,
        "boxes": [],
        "augmented_from": None,
    }
    if isinstance(chip, PosChip):
        feature_ids = chip.label_feature_ids or [-1] * len(chip.label_bboxes)
        # Optional segmentation rings, index-aligned with the bboxes (empty unless
        # ChipConfig.save_polygons was set). Bbox stays the canonical geometry.
        polygons = getattr(chip, "label_polygons_norm", None) or []
        has_polygons = len(polygons) == len(chip.label_bboxes)
        for i, ((class_id, xc, yc, w, h), fid) in enumerate(
                zip(chip.label_bboxes, feature_ids)):
            box = {
                "feature_id": int(fid),
                "class_id": int(class_id),
                "bbox": [float(xc), float(yc), float(w), float(h)],
            }
            if has_polygons and polygons[i]:
                box["polygon"] = [float(v) for v in polygons[i]]
            record["boxes"].append(box)
    return record


def build_feature_table(labels_gdf: gpd.GeoDataFrame,
                        attribute_names: list[str],
                        source_image_column: str = None) -> dict:
    """
    Per-source-feature records keyed by feature_id (positional row index):
    {"class_id": int, "attributes": {name: 1|0|None}}. When
    `source_image_column` is given, each record also carries "source_image"
    (the raster the label was digitized on) as provenance.
    """
    labels_gdf = labels_gdf.reset_index(drop=True)
    attributes = parse_feature_attributes(labels_gdf, attribute_names)
    has_source = bool(source_image_column) and source_image_column in labels_gdf.columns
    features = {}
    for feature_id in range(len(labels_gdf)):
        record = {
            "class_id": int(labels_gdf.iloc[feature_id]["class"]),
            "attributes": attributes.get(feature_id, {}),
        }
        if has_source:
            value = labels_gdf.iloc[feature_id][source_image_column]
            record["source_image"] = (
                str(value).strip() if value is not None and value == value
                and str(value).strip() else None)
        features[str(feature_id)] = record
    return features


def build_manifest(chips: list[Chip],
                   classes: list[ClassDef],
                   attribute_names: list[str],
                   features: dict,
                   configs: dict = None,
                   master_seed: int = 42,
                   version: str = None) -> dict:
    """Assemble the manifest dict for a prepared dataset."""
    return {
        "odeon_version": version,
        "created": datetime.now().isoformat(),
        "master_seed": master_seed,
        "classes": [
            {"class_id": c.class_id, "class_name": c.class_name, "weight": c.weight}
            for c in sorted(classes, key=lambda c: c.class_id)
        ],
        "attributes": list(attribute_names),
        "configs": _jsonable(configs or {}),
        "features": features,
        "chips": [chip_record(c) for c in chips],
    }


def write_manifest(manifest: dict, prepared_dir: Path) -> Path:
    """Write manifest.json into the prepared directory. Returns its path."""
    out_path = Path(prepared_dir) / MANIFEST_NAME
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=1)
    return out_path


def load_manifest(prepared_dir: Path) -> dict:
    """Load manifest.json from a prepared directory."""
    manifest_path = Path(prepared_dir) / MANIFEST_NAME
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"No {MANIFEST_NAME} found in {prepared_dir}. "
            f"Run the data-preparation workflow first (ODEON >= 0.3)."
        )
    with open(manifest_path) as f:
        return json.load(f)


def chips_by_id(manifest: dict) -> dict[str, dict]:
    """Index the manifest's chip records by chip_id."""
    return {record["chip_id"]: record for record in manifest["chips"]}


def classes_from_manifest(manifest: dict) -> list[ClassDef]:
    """Rebuild ClassDef objects from a manifest."""
    return [
        ClassDef(class_id=c["class_id"], class_name=c["class_name"],
                 weight=c.get("weight", 1.0))
        for c in manifest["classes"]
    ]


def set_feature_attributes(manifest: dict,
                           feature_id: int,
                           values: dict) -> None:
    """Merge attribute values (1/0/None) into one feature's record in-place."""
    feature = manifest["features"].setdefault(
        str(feature_id), {"class_id": -1, "attributes": {}})
    feature["attributes"].update(values)
