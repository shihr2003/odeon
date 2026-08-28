"""
Dataset access layer for the ODEON web app.

Wraps a prepared dataset directory (manifest.json + chip PNGs + YOLO labels)
behind the read/query/save operations the API needs. Every box edit keeps the
on-disk label representations aligned: the YOLO .txt file, the manifest chip
record, and — when present — the split's COCO annotations.json. Attribute
edits go straight into manifest["features"], the same place MA training reads.

Author: Casey H. Shi
"""

import json
import os
from pathlib import Path

import cv2

from data.manifest import load_manifest, set_feature_attributes
from data.prepare import write_yolo_labels

ATTRIBUTE_NAME_CHARS = "abcdefghijklmnopqrstuvwxyz0123456789_"


class DatasetError(Exception):
    """User-facing dataset problem (unknown chip, invalid boxes, ...)."""


# ── Manifest loading / saving (cached per prepared_dir, mtime-checked) ───────

_cache: dict[str, tuple[float, dict]] = {}


def _manifest_path(prepared_dir: Path) -> Path:
    return Path(prepared_dir) / "manifest.json"


def load(prepared_dir: Path) -> dict:
    """Load (and cache) the manifest; reload if the file changed on disk."""
    path = _manifest_path(prepared_dir)
    if not path.exists():
        raise DatasetError(f"No manifest.json in {prepared_dir}.")
    mtime = path.stat().st_mtime
    cached = _cache.get(str(path))
    if cached and cached[0] == mtime:
        return cached[1]
    manifest = load_manifest(Path(prepared_dir))
    _cache[str(path)] = (mtime, manifest)
    return manifest


def save(prepared_dir: Path, manifest: dict) -> None:
    """Atomically rewrite manifest.json (same format as data.manifest)."""
    path = _manifest_path(prepared_dir)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=1)
    os.replace(tmp, path)
    _cache[str(path)] = (path.stat().st_mtime, manifest)


# ── Summaries and queries ────────────────────────────────────────────────────

def summary(prepared_dir: Path) -> dict:
    """Project overview: classes, chip counts, box counts, attribute progress."""
    manifest = load(prepared_dir)
    splits: dict[str, dict] = {}
    n_boxes = 0
    class_box_counts: dict[int, int] = {}
    for record in manifest["chips"]:
        s = splits.setdefault(record["split"],
                              {"total": 0, "pos": 0, "neg": 0, "augmented": 0})
        s["total"] += 1
        s[record["kind"]] = s.get(record["kind"], 0) + 1
        if record["augmented_from"]:
            s["augmented"] += 1
        n_boxes += len(record["boxes"])
        for box in record["boxes"]:
            class_box_counts[box["class_id"]] = \
                class_box_counts.get(box["class_id"], 0) + 1

    features = manifest["features"]
    attributes = manifest["attributes"]
    attr_progress = {}
    for name in attributes:
        labeled = positive = 0
        for feature in features.values():
            value = feature["attributes"].get(name)
            if value is not None:
                labeled += 1
                positive += int(value)
        attr_progress[name] = {"labeled": labeled, "positive": positive}

    return {
        "odeon_version": manifest.get("odeon_version"),
        "created": manifest.get("created"),
        "master_seed": manifest.get("master_seed"),
        "classes": manifest["classes"],
        "attributes": attributes,
        "splits": splits,
        "n_chips": len(manifest["chips"]),
        "n_boxes": n_boxes,
        "n_features": len(features),
        "class_box_counts": {str(k): v for k, v in class_box_counts.items()},
        "attribute_progress": attr_progress,
    }


def list_chips(prepared_dir: Path, split: str = None, kind: str = None,
               class_id: int = None, include_augmented: bool = False,
               query: str = "", page: int = 1, per_page: int = 60) -> dict:
    """Filtered, paginated chip records (light fields only)."""
    manifest = load(prepared_dir)
    query = (query or "").strip().lower()

    matches = []
    for record in manifest["chips"]:
        if split and record["split"] != split:
            continue
        if kind and record["kind"] != kind:
            continue
        if not include_augmented and record["augmented_from"]:
            continue
        if class_id is not None and \
                class_id not in {b["class_id"] for b in record["boxes"]}:
            continue
        if query and query not in record["chip_id"].lower():
            continue
        matches.append(record)

    start = (page - 1) * per_page
    items = [{
        "chip_id": r["chip_id"],
        "split": r["split"],
        "kind": r["kind"],
        "augmented_from": r["augmented_from"],
        "n_boxes": len(r["boxes"]),
        "class_ids": sorted({b["class_id"] for b in r["boxes"]}),
        # geometry included so the gallery can overlay boxes on thumbnails
        "boxes": [{"class_id": b["class_id"], "bbox": b["bbox"]}
                  for b in r["boxes"]],
    } for r in matches[start:start + per_page]]

    return {"total": len(matches), "page": page, "per_page": per_page,
            "items": items}


def _find_chip(manifest: dict, chip_id: str) -> dict:
    for record in manifest["chips"]:
        if record["chip_id"] == chip_id:
            return record
    raise DatasetError(f"Unknown chip: {chip_id}")


def get_chip(prepared_dir: Path, chip_id: str) -> dict:
    manifest = load(prepared_dir)
    record = _find_chip(manifest, chip_id)
    return {
        "chip_id": record["chip_id"],
        "split": record["split"],
        "kind": record["kind"],
        "augmented_from": record["augmented_from"],
        "source_image": record["source_image"],
        "boxes": record["boxes"],
        "classes": manifest["classes"],
    }


def chip_image_path(prepared_dir: Path, chip_id: str) -> Path:
    manifest = load(prepared_dir)
    record = _find_chip(manifest, chip_id)
    path = Path(prepared_dir) / record["split"] / "images" / f"{chip_id}.png"
    if not path.exists():
        raise DatasetError(f"Chip image missing on disk: {path}")
    return path


def chip_thumbnail_png(prepared_dir: Path, chip_id: str, size: int = 256) -> bytes:
    """Downscaled chip PNG for the gallery grid."""
    image = cv2.imread(str(chip_image_path(prepared_dir, chip_id)))
    if image is None:
        raise DatasetError(f"Unreadable chip image: {chip_id}")
    h, w = image.shape[:2]
    scale = size / max(h, w)
    if scale < 1.0:
        image = cv2.resize(image, (max(1, round(w * scale)),
                                   max(1, round(h * scale))),
                           interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise DatasetError(f"Could not encode thumbnail for {chip_id}")
    return buf.tobytes()


# ── Box editing ──────────────────────────────────────────────────────────────

def _clamped_bbox(bbox: list) -> list[float]:
    """Clamp a normalized (xc, yc, w, h) bbox to the chip; reject degenerates."""
    if len(bbox) != 4:
        raise DatasetError(f"bbox must be [xc, yc, w, h], got {bbox}")
    xc, yc, w, h = (float(v) for v in bbox)
    x0 = max(0.0, min(1.0, xc - w / 2))
    x1 = max(0.0, min(1.0, xc + w / 2))
    y0 = max(0.0, min(1.0, yc - h / 2))
    y1 = max(0.0, min(1.0, yc + h / 2))
    if x1 - x0 < 1e-4 or y1 - y0 < 1e-4:
        raise DatasetError("Box collapsed to zero size after clamping.")
    return [round((x0 + x1) / 2, 6), round((y0 + y1) / 2, 6),
            round(x1 - x0, 6), round(y1 - y0, 6)]


def _clamped_polygon(coords) -> list[float] | None:
    """
    Clean an incoming flat normalized polygon [x1, y1, ...]: require an even
    length and >= 3 vertices, clamp every coord to [0, 1]. Returns None to drop
    the ring (the box then keeps just its bbox).
    """
    if not coords or len(coords) < 6 or len(coords) % 2 != 0:
        return None
    return [round(max(0.0, min(1.0, float(v))), 6) for v in coords]


def _bbox_from_polygon(coords: list[float]) -> list[float]:
    """Normalized (xc, yc, w, h) enclosing a flat normalized polygon ring."""
    xs, ys = coords[0::2], coords[1::2]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    return [round((x0 + x1) / 2, 6), round((y0 + y1) / 2, 6),
            round(x1 - x0, 6), round(y1 - y0, 6)]


def save_boxes(prepared_dir: Path, chip_id: str, boxes: list[dict]) -> dict:
    """
    Persist an edited box list for one chip: YOLO label file, manifest record
    (kind follows box presence, so MA training sees new positives), and the
    split's COCO annotations.json when it exists. Augmented chips are
    read-only — re-run augmentation after editing their source instead.
    """
    prepared_dir = Path(prepared_dir)
    manifest = load(prepared_dir)
    record = _find_chip(manifest, chip_id)
    if record["augmented_from"]:
        raise DatasetError(
            f"{chip_id} is an augmented copy of {record['augmented_from']} "
            f"and is read-only. Edit the source chip instead."
        )

    valid_ids = {c["class_id"] for c in manifest["classes"]}
    cleaned = []
    for box in boxes:
        class_id = int(box.get("class_id", -1))
        if class_id not in valid_ids:
            raise DatasetError(f"Unknown class_id: {class_id}")
        # A polygon (when present) is the richer geometry; derive the bbox from it
        # so the canonical bbox always encloses the ring. Bbox stays in the .txt.
        polygon = _clamped_polygon(box.get("polygon"))
        if polygon is not None:
            bbox = _bbox_from_polygon(polygon)
            if bbox[2] < 1e-4 or bbox[3] < 1e-4:
                raise DatasetError("Polygon collapsed to zero size after clamping.")
        else:
            bbox = _clamped_bbox(box.get("bbox", []))
        entry = {
            "feature_id": int(box.get("feature_id", -1)),
            "class_id": class_id,
            "bbox": bbox,
        }
        if polygon is not None:
            entry["polygon"] = polygon
        cleaned.append(entry)

    label_path = (prepared_dir / record["split"] / "labels" / f"{chip_id}.txt")
    label_path.parent.mkdir(parents=True, exist_ok=True)
    write_yolo_labels(label_path,
                      [b["bbox"] for b in cleaned],
                      [b["class_id"] for b in cleaned])

    record["boxes"] = cleaned
    record["kind"] = "pos" if cleaned else "neg"
    save(prepared_dir, manifest)
    save_polygons = bool(
        manifest.get("configs", {}).get("chip", {}).get("save_polygons"))
    _sync_coco(prepared_dir, record["split"], chip_id, cleaned, save_polygons)
    return {"chip_id": chip_id, "n_boxes": len(cleaned), "kind": record["kind"]}


def _sync_coco(prepared_dir: Path, split: str, chip_id: str,
               boxes: list[dict], save_polygons: bool = False) -> None:
    """
    Rewrite one image's annotations inside the split's COCO file, if any.
    When the dataset was prepared with polygons, each annotation also gets a
    `segmentation` — the box's real ring, or the bbox rectangle as a fallback —
    mirroring data.coco.yolo_to_coco so the two stay consistent after edits.
    """
    coco_path = Path(prepared_dir) / split / "annotations.json"
    if not coco_path.exists():
        return
    with open(coco_path) as f:
        coco = json.load(f)

    image_entry = next((i for i in coco.get("images", [])
                        if i.get("file_name") == f"{chip_id}.png"), None)
    if image_entry is None:
        return                          # image never made it into COCO; skip

    width, height = image_entry["width"], image_entry["height"]
    kept = [a for a in coco.get("annotations", [])
            if a.get("image_id") != image_entry["id"]]
    next_id = max((a["id"] for a in kept), default=0) + 1
    for box in boxes:
        xc, yc, w, h = box["bbox"]
        pw, ph = w * width, h * height
        x0, y0 = round(xc * width - pw / 2, 2), round(yc * height - ph / 2, 2)
        annotation = {
            "id": next_id,
            "image_id": image_entry["id"],
            "category_id": box["class_id"] + 1,     # 0 = background in COCO
            "bbox": [x0, y0, round(pw, 2), round(ph, 2)],
            "area": round(pw * ph, 2),
            "iscrowd": 0,
        }
        polygon = box.get("polygon")
        if polygon:                                 # normalized -> absolute pixels
            ring = []
            for k in range(0, len(polygon) - 1, 2):
                ring.append(round(polygon[k] * width, 2))
                ring.append(round(polygon[k + 1] * height, 2))
            annotation["segmentation"] = [ring]
        elif save_polygons:                         # keep every instance masked
            annotation["segmentation"] = [
                [x0, y0, round(x0 + pw, 2), y0,
                 round(x0 + pw, 2), round(y0 + ph, 2), x0, round(y0 + ph, 2)]]
        kept.append(annotation)
        next_id += 1
    coco["annotations"] = kept

    tmp = coco_path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(coco, f)
    os.replace(tmp, coco_path)


# ── Features and attributes (MA stage) ───────────────────────────────────────

def _feature_locations(manifest: dict) -> dict[int, tuple[dict, dict]]:
    """feature_id -> (chip record, box), preferring non-augmented chips."""
    locations: dict[int, tuple[dict, dict]] = {}
    for record in manifest["chips"]:
        if record["kind"] != "pos" or record["augmented_from"]:
            continue
        for box in record["boxes"]:
            feature_id = int(box["feature_id"])
            if feature_id >= 0 and feature_id not in locations:
                locations[feature_id] = (record, box)
    return locations


def list_features(prepared_dir: Path, class_id: int = None,
                  attribute: str = None, value: str = None,
                  page: int = 1, per_page: int = 48) -> dict:
    """
    Feature records for the attribute-labeling view. `value` filters by the
    state of `attribute`: "1", "0" or "none" (unlabeled).
    """
    manifest = load(prepared_dir)
    class_names = {c["class_id"]: c["class_name"] for c in manifest["classes"]}
    locations = _feature_locations(manifest)

    matches = []
    for feature_id in sorted(locations):
        feature = manifest["features"].get(str(feature_id))
        if feature is None:
            continue
        if class_id is not None and feature["class_id"] != class_id:
            continue
        if attribute and attribute in manifest["attributes"]:
            state = feature["attributes"].get(attribute)
            wanted = {"1": 1, "0": 0, "none": None}.get(value, "skip")
            if wanted != "skip" and state != wanted:
                continue
        record, box = locations[feature_id]
        matches.append({
            "feature_id": feature_id,
            "class_id": feature["class_id"],
            "class_name": class_names.get(feature["class_id"],
                                          str(feature["class_id"])),
            "attributes": {name: feature["attributes"].get(name)
                           for name in manifest["attributes"]},
            "chip_id": record["chip_id"],
            "split": record["split"],
        })

    start = (page - 1) * per_page
    return {"total": len(matches), "page": page, "per_page": per_page,
            "attributes": manifest["attributes"],
            "items": matches[start:start + per_page]}


def feature_crop_png(prepared_dir: Path, feature_id: int,
                     margin: float = 0.5, size: int = 320) -> bytes:
    """Context-padded crop of one feature, using the MA stage's own cropper."""
    # Lazy import: data.attributes pulls in torch, which the rest of the web
    # app never needs. First crop request pays the import once.
    from data.attributes import crop_feature

    manifest = load(prepared_dir)
    location = _feature_locations(manifest).get(int(feature_id))
    if location is None:
        raise DatasetError(f"No chip contains feature {feature_id}.")
    record, box = location

    image = cv2.imread(str(chip_image_path(prepared_dir, record["chip_id"])))
    if image is None:
        raise DatasetError(f"Unreadable chip image: {record['chip_id']}")
    crop = crop_feature(image, tuple(box["bbox"]), margin)

    h, w = crop.shape[:2]
    scale = size / max(h, w)
    if scale < 1.0:
        crop = cv2.resize(crop, (max(1, round(w * scale)),
                                 max(1, round(h * scale))),
                          interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", crop)
    if not ok:
        raise DatasetError(f"Could not encode crop for feature {feature_id}")
    return buf.tobytes()


def set_attributes(prepared_dir: Path, feature_id: int, values: dict) -> dict:
    """Set attribute values (1/0/None) on one feature and persist."""
    manifest = load(prepared_dir)
    known = set(manifest["attributes"])
    cleaned = {}
    for name, value in values.items():
        if name not in known:
            raise DatasetError(f"Unknown attribute: {name}")
        if value not in (0, 1, None):
            raise DatasetError(f"Attribute values must be 1, 0 or null "
                               f"(got {name}={value!r}).")
        cleaned[name] = value
    if str(feature_id) not in manifest["features"]:
        raise DatasetError(f"Unknown feature: {feature_id}")

    set_feature_attributes(manifest, int(feature_id), cleaned)
    save(prepared_dir, manifest)
    feature = manifest["features"][str(feature_id)]
    return {"feature_id": int(feature_id), "attributes": feature["attributes"]}


def add_attribute(prepared_dir: Path, name: str) -> list[str]:
    """Append a new (empty) attribute column and persist. Returns all names."""
    name = name.strip().lower().replace(" ", "_").replace("-", "_")
    if not name or any(ch not in ATTRIBUTE_NAME_CHARS for ch in name):
        raise DatasetError(
            "Attribute names may only use letters, digits and underscores.")
    manifest = load(prepared_dir)
    if name in manifest["attributes"]:
        raise DatasetError(f"Attribute already exists: {name}")
    manifest["attributes"].append(name)
    save(prepared_dir, manifest)
    return manifest["attributes"]
