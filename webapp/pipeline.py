"""
Headless pipeline orchestration for web-app jobs.

These functions mirror the CLI workflows in main.py but take a plain config
dict instead of prompting — the exact reuse the stage functions were designed
for. They run inside a job subprocess (webapp.runner), print progress to the
job log, and return an outputs dict recorded in job.json.

Author: Casey H. Shi
"""

import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from config import (
    ProjConfig, ChipConfig, NegSamplingConfig, SplitConfig, BalanceConfig,
    AugmentationConfig, TrainConfig, InferenceConfig, MATrainConfig,
    MAInferenceConfig,
)
from webapp import registry

MAX_OVERVIEW_PX = 1600      # results-viewer raster downscale ceiling


def _build_proj_config(name: str, output_dir: Path) -> ProjConfig:
    """Same path layout as main._build_proj_config (kept prompt-free here)."""
    project_dir = Path(output_dir) / name
    return ProjConfig(
        project_name=name, output_dir=Path(output_dir), project_dir=project_dir,
        input_dir=project_dir / "input", training_dir=project_dir / "training_data",
        chips_dir=project_dir / "tiles", pos_chips_dir=project_dir / "pos",
        neg_chips_dir=project_dir / "neg", prepared_dir=project_dir / "prepared",
        weights_dir=project_dir / "weights", logs_dir=project_dir / "logs",
        pred_dir=project_dir / "predictions",
    )


def _proj_config_for_prepared(prepared_dir: Path, name: str) -> ProjConfig:
    """
    ProjConfig rooted at an existing prepared dataset: weights/logs/predictions
    live next to it (prepared_dir's parent — the project dir in the standard
    layout, and a sensible home for arbitrary registered folders too).
    """
    prepared_dir = Path(prepared_dir)
    root = prepared_dir.parent
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name) or "project"
    return ProjConfig(
        project_name=safe, output_dir=root.parent, project_dir=root,
        input_dir=root / "input", training_dir=root / "training_data",
        chips_dir=root / "tiles", pos_chips_dir=root / "pos",
        neg_chips_dir=root / "neg", prepared_dir=prepared_dir,
        weights_dir=root / "weights", logs_dir=root / "logs",
        pred_dir=root / "predictions",
    )


def _run_config(prepared_dir: Path, name: str, run_label: str) -> ProjConfig:
    """
    Like _proj_config_for_prepared, but weights/logs/predictions live in a
    unique per-run folder (<root>/runs/<run_label>/) so concurrent or repeated
    training runs on the same project never overwrite each other's outputs.
    """
    prepared_dir = Path(prepared_dir)
    root = prepared_dir.parent
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name) or "project"
    run_dir = root / "runs" / run_label
    return ProjConfig(
        project_name=safe, output_dir=root.parent, project_dir=root,
        input_dir=root / "input", training_dir=root / "training_data",
        chips_dir=root / "tiles", pos_chips_dir=root / "pos",
        neg_chips_dir=root / "neg", prepared_dir=prepared_dir,
        weights_dir=run_dir / "weights", logs_dir=run_dir / "logs",
        pred_dir=run_dir / "predictions",
    )


def _run_label(tag: str) -> str:
    """Unique, sortable, human-readable run folder name: <timestamp>_<tag>."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe_tag = "".join(c if c.isalnum() or c in "-_" else "_" for c in tag)
    return f"{stamp}_{safe_tag}"


def _project_prepared_dir(project_id: str) -> Path:
    return Path(registry.get_project(project_id)["prepared_dir"])


# ═════════════════════════════════════════════════════════════════════════════
#  Prepare (data import → chips → split → balance → augment → dataset)
# ═════════════════════════════════════════════════════════════════════════════

def run_prepare(cfg: dict, update) -> dict:
    from data_io.raster import read_all_images
    from data_io.vector import read_geojson, parse_classes_file, reproject_to_crs
    from tiling.positive import extract_positive_chips
    from tiling.negative import extract_neg_centers
    from data.prepare import (
        create_prepared_dirs, split_dataset, format_yolo, write_data_yaml,
    )
    from data.coco import yolo_to_coco
    from data.balance import balance_chips_pipeline
    from data.manifest import build_manifest, build_feature_table, write_manifest

    seed = int(cfg.get("master_seed", 42))
    proj = _build_proj_config(cfg["project_name"], Path(cfg["output_dir"]))
    for attr in ("project_dir", "pos_chips_dir", "neg_chips_dir",
                 "prepared_dir", "weights_dir", "logs_dir", "pred_dir"):
        getattr(proj, attr).mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Importing data — project {proj.project_dir}")
    images_src = read_all_images(Path(cfg["images_dir"]))
    labels_gdf = read_geojson(Path(cfg["labels_path"]))
    classes = parse_classes_file(Path(cfg["classes_path"]))
    labels_gdf = reproject_to_crs(labels_gdf, images_src[0].crs_epsg)
    labels_gdf = labels_gdf.reset_index(drop=True)
    attribute_columns = list(cfg.get("attribute_columns") or [])
    source_image_column = cfg.get("source_image_column") or None
    if source_image_column and source_image_column not in labels_gdf.columns:
        print(f"      note: source-image column '{source_image_column}' not in "
              f"labels — falling back to automatic image selection.")
        source_image_column = None
    print(f"      {len(images_src)} rasters, {len(labels_gdf)} labels, "
          f"{len(classes)} classes, attributes: {attribute_columns or 'none'}, "
          f"source-image column: {source_image_column or 'none'}")

    chip_cfg = ChipConfig(
        chip_size=int(cfg.get("chip_size", 512)),
        rand_offset_max=int(cfg.get("rand_offset_max",
                                    round(int(cfg.get("chip_size", 512)) * 0.5))),
        nodata_max_fraction=float(cfg.get("nodata_max_fraction", 0.25)),
        random_seed=seed,
        save_polygons=bool(cfg.get("save_polygons", False)),
    )
    neg_cfg = NegSamplingConfig(
        neg_count=int(cfg.get("neg_count", 100)),
        min_distance_px=float(cfg.get("min_distance_px", 1000)),
        hard_negative_gjson_path=(Path(cfg["hard_negative_path"])
                                  if cfg.get("hard_negative_path") else None),
    )

    print("[2/6] Extracting positive chips…")
    t0 = time.time()
    pos = extract_positive_chips(labels_gdf=labels_gdf, images_src=images_src,
                                 chip_cfg=chip_cfg,
                                 pos_output_dir=proj.pos_chips_dir,
                                 model_type="yolo",
                                 source_image_column=source_image_column)
    print(f"      {len(pos)} positive chips ({time.time() - t0:.1f}s)")

    print("[3/6] Sampling negative chips…")
    neg = extract_neg_centers(neg_cfg=neg_cfg, images_src=images_src,
                              chip_cfg=chip_cfg,
                              neg_output_dir=proj.neg_chips_dir,
                              pos_centers=[(c.center_geo[0], c.center_geo[1])
                                           for c in pos],
                              seed=seed)
    print(f"      {len(neg)} negative chips")

    print("[4/6] Splitting and balancing…")
    split_cfg = SplitConfig(train_ratio=float(cfg.get("train_ratio", 0.7)),
                            val_ratio=float(cfg.get("val_ratio", 0.2)),
                            stratify_by_class=bool(cfg.get("stratify", True)),
                            random_seed=seed)
    split_chips = split_dataset(pos + neg, split_cfg)
    bal_cfg = BalanceConfig(
        weighted_loss=bool(cfg.get("weighted_loss", False)),
        auto_ratio=bool(cfg.get("auto_ratio", False)),
        oversample_ratio=float(cfg.get("oversample_ratio", 1.0)),
        undersample_ratio=float(cfg.get("undersample_ratio", 1.0)),
        fl_gamma=float(cfg.get("fl_gamma", 0.0)),
    )
    balanced = balance_chips_pipeline(split_chips, bal_cfg, classes, seed)
    counts = Counter(c.data_split for c in balanced)
    print(f"      train={counts.get('train', 0)}, val={counts.get('val', 0)}, "
          f"test={counts.get('test', 0)}")

    print("[5/6] Formatting dataset (YOLO + COCO)… "
          f"(polygons: {'on' if chip_cfg.save_polygons else 'off'})")
    prep_dir = create_prepared_dirs(proj.prepared_dir)
    format_yolo(balanced, prep_dir)
    write_data_yaml(prepared_out_dir=prep_dir, classes=classes,
                    train_path=prep_dir / "train" / "images",
                    val_path=prep_dir / "val" / "images",
                    test_path=prep_dir / "test" / "images")
    # Augmentation is now a separate, re-runnable step (run_augment) so users can
    # review/edit chips first — this produces original chips only.
    manifest = build_manifest(
        chips=balanced, classes=classes, attribute_names=attribute_columns,
        features=build_feature_table(labels_gdf, attribute_columns,
                                     source_image_column=source_image_column),
        configs={"chip": chip_cfg, "negative_sampling": neg_cfg,
                 "split": split_cfg, "balance": bal_cfg},
        master_seed=seed, version=cfg.get("odeon_version"),
    )
    yolo_to_coco(prep_dir, classes, manifest)
    write_manifest(manifest, prep_dir)

    print("[6/6] Registering project…")
    try:
        project = registry.add_project(cfg["project_name"], str(prep_dir))
        project_id = project["id"]
    except registry.RegistryError as e:      # e.g. already registered
        print(f"      note: {e}")
        project_id = next((p["id"] for p in registry.list_projects()
                           if Path(p["prepared_dir"]) == prep_dir), None)
    print(f"Prepared dataset ready: {prep_dir}")
    return {"prepared_dir": str(prep_dir), "project_id": project_id}


# ═════════════════════════════════════════════════════════════════════════════
#  Augmentation (separate, re-runnable step over a prepared dataset)
# ═════════════════════════════════════════════════════════════════════════════

def run_augment(cfg: dict, update) -> dict:
    """
    (Re)generate augmented training chips for an existing project. Idempotent:
    previous augmentations are cleared first, and labels are read from the
    manifest so chip edits (and polygons) are picked up. Rebuilds COCO after.
    """
    from dataclasses import asdict
    from data.manifest import load_manifest, write_manifest, classes_from_manifest
    from data.augment import augment_training_data
    from data.coco import yolo_to_coco

    project = registry.get_project(cfg["project_id"])
    prepared_dir = Path(project["prepared_dir"])
    manifest = load_manifest(prepared_dir)

    aug_cfg = AugmentationConfig(
        horizontal_flip=bool(cfg.get("horizontal_flip", True)),
        vertical_flip=bool(cfg.get("vertical_flip", True)),
        random_rotate_degrees=float(cfg.get("random_rotate_degrees", 0.0)),
        random_brightness=float(cfg.get("random_brightness", 0.1)),
        random_contrast=float(cfg.get("random_contrast", 0.1)),
        gaussian_noise_std=float(cfg.get("gaussian_noise_std", 0.0)),
        n_augmentations=int(cfg.get("n_augmentations", 2)),
        random_seed=int(manifest.get("master_seed", 42)),
    )

    print(f"Augmenting training split of {project['name']} — "
          f"{aug_cfg.n_augmentations} copies/chip, seed {aug_cfg.random_seed}")
    n_aug = augment_training_data(prepared_dir, aug_cfg, manifest)
    # Record the augmentation actually applied, then rebuild COCO + persist.
    manifest.setdefault("configs", {})["augmentation"] = asdict(aug_cfg)
    yolo_to_coco(prepared_dir, classes_from_manifest(manifest), manifest)
    write_manifest(manifest, prepared_dir)

    n_train = sum(1 for c in manifest["chips"] if c["split"] == "train")
    print(f"Done: {n_aug} augmented chips ({n_train} total train chips).")
    return {"n_augmented": n_aug, "n_train": n_train,
            "project_id": cfg["project_id"], "prepared_dir": str(prepared_dir)}


# ═════════════════════════════════════════════════════════════════════════════
#  Training (OD and MA)
# ═════════════════════════════════════════════════════════════════════════════

def run_train_od(cfg: dict, update) -> dict:
    from data.manifest import load_manifest
    from train.trainer import train, variant_of
    from utils.device import get_device

    project = registry.get_project(cfg["project_id"])
    prepared_dir = Path(project["prepared_dir"])
    manifest = load_manifest(prepared_dir)

    known = {f for f in TrainConfig.__dataclass_fields__}
    train_cfg = TrainConfig(**{k: v for k, v in cfg.items() if k in known})
    train_cfg.random_seed = manifest.get("master_seed", 42)

    # Unique per-run output folder so repeated runs don't clobber each other.
    run_label = _run_label(f"{train_cfg.model_type}_{variant_of(train_cfg)}")
    proj = _run_config(prepared_dir, project["name"], run_label)
    proj.weights_dir.mkdir(parents=True, exist_ok=True)
    proj.logs_dir.mkdir(parents=True, exist_ok=True)

    log_csv = proj.logs_dir / "training_log.csv"
    update(outputs={"log_csv": str(log_csv), "run_label": run_label,
                    "run_dir": str(proj.weights_dir.parent)})

    device = get_device()
    if train_cfg.frcnn_backbone_weights:
        print(f"Custom backbone init: {train_cfg.frcnn_backbone_weights}")
    if train_cfg.resume_checkpoint:
        print(f"Warm-start from checkpoint: {train_cfg.resume_checkpoint}")
    print(f"Training {train_cfg.model_type}/{variant_of(train_cfg)} on {device} "
          f"— {train_cfg.epochs} epochs → runs/{run_label}")
    data_arg = (prepared_dir / "data.yaml"
                if train_cfg.model_type in ("yolo", "rtdetr") else prepared_dir)
    t0 = time.time()
    best = train(data_arg, train_cfg, proj, device)
    print(f"Training finished in {time.time() - t0:.0f}s → {best}")
    return {"weights": str(best), "log_csv": str(log_csv),
            "model_type": train_cfg.model_type, "run_label": run_label}


def run_train_ma(cfg: dict, update) -> dict:
    from data.manifest import load_manifest
    from train.ma_trainer import train_ma_classifier
    from utils.device import get_device

    project = registry.get_project(cfg["project_id"])
    prepared_dir = Path(project["prepared_dir"])
    manifest = load_manifest(prepared_dir)
    if not manifest["attributes"]:
        raise RuntimeError(
            "This dataset has no attributes to train on. Label attributes in "
            "the Attributes tab (or import an annotation CSV) first.")

    known = {f for f in MATrainConfig.__dataclass_fields__}
    ma_cfg = MATrainConfig(**{k: v for k, v in cfg.items() if k in known})
    ma_cfg.random_seed = manifest.get("master_seed", 42)

    run_label = _run_label(f"ma_{ma_cfg.backbone}")
    proj = _run_config(prepared_dir, project["name"], run_label)
    proj.weights_dir.mkdir(parents=True, exist_ok=True)
    proj.logs_dir.mkdir(parents=True, exist_ok=True)

    log_csv = proj.logs_dir / "ma_training_log.csv"
    update(outputs={"log_csv": str(log_csv), "run_label": run_label,
                    "run_dir": str(proj.weights_dir.parent)})

    device = get_device()
    if ma_cfg.resume_checkpoint:
        print(f"Warm-start from checkpoint: {ma_cfg.resume_checkpoint}")
    print(f"Training MA classifier ({ma_cfg.backbone}) on {device} — "
          f"attributes: {', '.join(manifest['attributes'])}")
    t0 = time.time()
    weights = train_ma_classifier(prepared_dir, ma_cfg, proj, device)
    print(f"MA training finished in {time.time() - t0:.0f}s → {weights}")
    return {"weights": str(weights), "log_csv": str(log_csv), "run_label": run_label}


# ═════════════════════════════════════════════════════════════════════════════
#  Inference + results bundle for the viewer
# ═════════════════════════════════════════════════════════════════════════════

def _overview_png(image_meta, out_path: Path) -> tuple[int, int]:
    """Downscaled, contrast-stretched RGB overview of a raster. Returns (w, h)."""
    import cv2
    import numpy as np
    import rasterio

    with rasterio.open(image_meta.path) as src:
        scale = min(1.0, MAX_OVERVIEW_PX / max(src.width, src.height))
        w, h = max(1, round(src.width * scale)), max(1, round(src.height * scale))
        arr = src.read(out_shape=(src.count, h, w)).astype("float32")

    bands = arr[:3] if arr.shape[0] >= 3 else np.repeat(arr[:1], 3, axis=0)
    stretched = []
    for band in bands:
        lo, hi = np.percentile(band, (2, 98))
        stretched.append(np.clip((band - lo) / max(hi - lo, 1e-6), 0, 1) * 255)
    rgb = np.stack(stretched, axis=-1).astype("uint8")
    cv2.imwrite(str(out_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return w, h


def run_infer(cfg: dict, update) -> dict:
    import torch
    from data_io.raster import read_all_images
    from data_io.export import pred_to_geodf, export_geojson, export_csv, visualization
    from inference.predict import predict_tiles, export_detection_crops, crop_name
    from inference.ma_predict import classify_crops
    from inference.postprocess import (
        filter_by_confidence, merge_chip_predictions, apply_nms,
    )
    from utils.device import get_device

    project = registry.get_project(cfg["project_id"])
    prepared_dir = Path(project["prepared_dir"])
    run_dir = prepared_dir.parent / "predictions" / cfg["job_id"]
    results_dir = Path(cfg["results_dir"])
    for d in (run_dir, results_dir):
        d.mkdir(parents=True, exist_ok=True)

    inf_cfg = InferenceConfig(
        batch_size=int(cfg.get("batch_size", 8)),
        tile_size=int(cfg.get("tile_size", 512)),
        overlap=float(cfg.get("overlap", 0.1)),
        confidence_threshold=float(cfg.get("confidence_threshold", 0.5)),
        nms_iou_threshold=float(cfg.get("nms_iou_threshold", 0.3)),
    )
    weights = Path(cfg["weights_path"])
    model_type = cfg.get("model_type", "yolo")
    device = get_device()
    images = read_all_images(Path(cfg["images_dir"]))
    print(f"Inference: {len(images)} raster(s), {model_type} weights {weights.name}, "
          f"device {device}")

    results = []
    for i, meta in enumerate(images, 1):
        stem = meta.path.stem
        print(f"[{i}/{len(images)}] {stem}…")
        t0 = time.time()
        raw = predict_tiles(weights, meta, inf_cfg, device, model_type=model_type)
        preds = apply_nms(
            filter_by_confidence(merge_chip_predictions(raw, meta),
                                 inf_cfg.confidence_threshold),
            inf_cfg.nms_iou_threshold)
        results.append((meta, preds))
        print(f"      {len(preds)} detections ({time.time() - t0:.1f}s)")

    # Optional MA classification of the detections
    attr_names = []
    if cfg.get("ma_weights_path"):
        ma_weights = Path(cfg["ma_weights_path"])
        crop_margin = torch.load(str(ma_weights),
                                 map_location="cpu").get("crop_margin", 0.5)
        crops_dir = run_dir / "crops"
        n_crops = sum(export_detection_crops(p, m, crops_dir, crop_margin)
                      for m, p in results if p)
        if n_crops:
            print(f"Classifying {n_crops} detection crops with the MA model…")
            _, probs, attr_names = classify_crops(
                crops_dir, ma_weights, MAInferenceConfig(), device)
            for meta, preds in results:
                for pred in preds:
                    pred.attributes = probs.get(crop_name(meta.path.stem,
                                                          pred.pred_id))
            print(f"      attributes attached: {', '.join(attr_names)}")
    elif cfg.get("export_crops"):
        margin = float(cfg.get("crop_margin", 0.5))
        n = sum(export_detection_crops(p, m, run_dir / "crops", margin)
                for m, p in results if p)
        print(f"Exported {n} detection crops → {run_dir / 'crops'}")

    # Exports + viewer bundle
    print("Writing exports and results bundle…")
    bundle = {"job_id": cfg["job_id"], "created": time.time(),
              "params": {"weights": str(weights), "model_type": model_type,
                         **{k: getattr(inf_cfg, k) for k in
                            ("tile_size", "overlap", "confidence_threshold",
                             "nms_iou_threshold")}},
              "attributes": attr_names, "exports": [], "images": []}

    for meta, preds in results:
        stem = meta.path.stem
        overview = f"{stem}_overview.png"
        w, h = _overview_png(meta, results_dir / overview)
        minx, miny, maxx, maxy = meta.bounds
        span_x, span_y = max(maxx - minx, 1e-9), max(maxy - miny, 1e-9)

        detections = []
        if preds:
            gdf = pred_to_geodf(preds, meta.crs_epsg)
            if cfg.get("export_geojson", True):
                out = run_dir / f"{stem}_predictions.geojson"
                export_geojson(gdf, out)
                bundle["exports"].append(out.name)
            if cfg.get("export_csv", True):
                out = run_dir / f"{stem}_predictions.csv"
                export_csv(gdf, out)
                bundle["exports"].append(out.name)
            if cfg.get("export_viz", False):
                out = run_dir / f"{stem}_viz.png"
                visualization(meta, gdf, out)
                bundle["exports"].append(out.name)
        for pred in preds:
            gx0, gy0, gx1, gy1 = pred.bbox_geo
            x = (gx0 - minx) / span_x * w
            y = (maxy - gy1) / span_y * h
            detections.append({
                "class_id": pred.class_id, "class_name": pred.class_name,
                "confidence": round(float(pred.confidence), 4),
                "bbox_px": [round(x, 1), round(y, 1),
                            round((gx1 - gx0) / span_x * w, 1),
                            round((gy1 - gy0) / span_y * h, 1)],
                "bbox_geo": [round(v, 3) for v in pred.bbox_geo],
                "attributes": ({k: round(float(v), 3)
                                for k, v in pred.attributes.items()}
                               if pred.attributes else None),
            })
        bundle["images"].append({"name": stem, "file": overview,
                                 "width": w, "height": h,
                                 "n_detections": len(detections),
                                 "detections": detections})

    with open(results_dir / "results.json", "w") as f:
        json.dump(bundle, f)
    total = sum(img["n_detections"] for img in bundle["images"])
    print(f"Done: {total} detections across {len(images)} raster(s). "
          f"Exports → {run_dir}")
    return {"results_dir": str(results_dir), "run_dir": str(run_dir),
            "n_detections": total, "n_images": len(images)}
