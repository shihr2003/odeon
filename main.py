"""
ODEON — an Object Detection on Earth Observation for aNtiquity pipeline
Entry point and workflow orchestration. Six workflows share the same stage
functions: full pipeline, data preparation, OD training, OD inference,
MA (multi-attribute) training, and MA inference.
Author: Casey Shi

TO DO: add auto focal loss gamma value function.
"""

import sys
import time
import torch
from dataclasses import fields
from pathlib import Path
from collections import Counter

from config import (
    ProjConfig, ChipConfig, NegSamplingConfig, SplitConfig,
    BalanceConfig, AugmentationConfig, TrainConfig, InferenceConfig,
    MATrainConfig, MAInferenceConfig,
)
from cli.prompt import (
    console, print_header, print_section, print_success, print_error,
    print_warning, print_info, print_step, print_welcome_banner,
    print_completion_banner, prompt_str, prompt_int, prompt_float,
    prompt_path, prompt_yes_no, prompt_choice, prompt_multi_choice,
    display_summary, confirm_and_proceed,
)
from data_io.raster import read_all_images
from data_io.vector import (
    read_geojson, parse_classes_file, reproject_to_crs, detect_attribute_columns,
)
from data_io.export import pred_to_geodf, export_geojson, export_csv, visualization
from tiling.positive import extract_positive_chips
from tiling.negative import extract_neg_centers
from data.prepare import create_prepared_dirs, split_dataset, format_yolo, write_data_yaml
from data.coco import yolo_to_coco
from data.balance import balance_chips_pipeline
from data.augment import augment_training_data
from data.manifest import (
    build_manifest, build_feature_table, write_manifest, load_manifest,
    classes_from_manifest,
)
from data.attributes import export_annotation_template, import_annotation_csv
from train.trainer import train, variant_of
from train.ma_trainer import train_ma_classifier, MA_WEIGHTS_NAME
from inference.predict import predict_tiles, export_detection_crops, crop_name
from inference.ma_predict import classify_crops, merge_attributes_to_geojson
from inference.postprocess import filter_by_confidence, merge_chip_predictions, apply_nms
from utils.device import get_device

# Define version specifics
model_types = ["yolo", "rtdetr", "frcnn", "ssd"]
ODEON_VERSION = "0.3.00"
author_name = "SPARCL@Dartmouth"

# ═════════════════════════════════════════════════════════════════════════════
#  Helpers
# ═════════════════════════════════════════════════════════════════════════════

def _fmt_time(seconds: float) -> str:
    """Format elapsed time as human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    m, s = divmod(int(seconds), 60)
    if m < 60:
        return f"{m}m {s}s"
    h, m = divmod(m, 60)
    return f"{h}h {m}m {s}s"


def _run_stage(stage_name: str, func, *args, **kwargs):
    """Wrapper: execute pipeline stages with error handling and retry."""
    while True:
        try:
            return func(*args, **kwargs)
        except KeyboardInterrupt:
            print_warning("\nInterrupted by user.")
            print_info("\nThank you for choosing ODEON. Remember: This pipeline cannot replace human analysts.")
            sys.exit(1)
        except Exception as e:
            print_error(f"Stage '{stage_name}' failed: {e}")
            choice = prompt_choice(
                "What would you like to do?",
                ["Retry this stage", "Abort pipeline"],
                default=0,
            )
            if choice == 1:
                print_warning("Pipeline aborted.")
                sys.exit(1)


def _make_stepper(total: int):
    """Returns a step(title) function that prints sequential stage headers."""
    counter = {"n": 0}

    def step(title: str) -> None:
        counter["n"] += 1
        print_header(counter["n"], total, title)

    return step


def _build_proj_config(name: str, output_dir: Path) -> ProjConfig:
    """Construct ProjConfig — derives all sub-paths from output_dir/name."""
    project_dir = output_dir / name
    return ProjConfig(
        project_name=name,
        output_dir=output_dir,
        project_dir=project_dir,
        input_dir=project_dir / "input",
        training_dir=project_dir / "training_data",
        chips_dir=project_dir / "tiles",
        pos_chips_dir=project_dir / "pos",
        neg_chips_dir=project_dir / "neg",
        prepared_dir=project_dir / "prepared",
        weights_dir=project_dir / "weights",
        logs_dir=project_dir / "logs",
        pred_dir=project_dir / "predictions",
    )


def _create_project_dirs(proj_cfg: ProjConfig, full: bool = True) -> None:
    """Create project directory structure. If not full pipeline, only pred_dir."""
    dirs_created = 0
    for f in fields(proj_cfg):
        val = getattr(proj_cfg, f.name)
        if isinstance(val, Path) and f.name != "output_dir":
            if full or f.name == "pred_dir":
                val.mkdir(parents=True, exist_ok=True)
                print_step(f"Directory: {val}")
                dirs_created += 1
    print_success(f"{dirs_created} directories ready.")


# ── Shared pipeline stages (used by multiple workflows) ──────────────────────

def _run_inference_loop(inf_images, weights_path, inf_cfg, device,
                        model_type: str = "yolo"):
    """Run predict → merge → filter → NMS for each image. Returns results list."""
    results = []
    for i, img_meta in enumerate(inf_images, 1):
        stem = img_meta.path.stem
        print_step(f"[{i}/{len(inf_images)}] Processing {stem}...")
        t0 = time.time()
        raw = predict_tiles(weights_path, img_meta, inf_cfg, device,
                            model_type=model_type)
        merged = merge_chip_predictions(raw, img_meta)
        filtered = filter_by_confidence(merged, inf_cfg.confidence_threshold)
        final = apply_nms(filtered, inf_cfg.nms_iou_threshold)
        results.append((img_meta, final))
        print_info(f"  {stem}: {len(final)} detections ({_fmt_time(time.time() - t0)})")
    return results


def _run_export(results, export_cfg: dict, pred_dir: Path) -> None:
    """Export predictions for each image based on selected formats."""
    for img_meta, preds in results:
        stem = img_meta.path.stem
        if not preds:
            print_warning(f"No detections for {stem}, skipping export.")
            continue
        pred_gdf = pred_to_geodf(preds, img_meta.crs_epsg)
        if export_cfg["geojson"]:
            out = pred_dir / f"{stem}_predictions.geojson"
            export_geojson(pred_gdf, out)
            print_step(f"GeoJSON → {out}")
        if export_cfg["csv"]:
            out = pred_dir / f"{stem}_predictions.csv"
            export_csv(pred_gdf, out)
            print_step(f"CSV → {out}")
        if export_cfg["visualization"]:
            out = pred_dir / f"{stem}_viz.png"
            visualization(img_meta, pred_gdf, out)
            print_step(f"Visualization → {out}")


def _export_crops_for_results(results, crops_dir: Path, crop_margin: float) -> int:
    """Export detection crops (+ crops_index.csv) for every image's detections."""
    total = 0
    for img_meta, preds in results:
        if preds:
            total += export_detection_crops(preds, img_meta, crops_dir, crop_margin)
    return total


# ═════════════════════════════════════════════════════════════════════════════
#  Stage-specific prompting (called inline from workflow functions)
# ═════════════════════════════════════════════════════════════════════════════

def _ask_pipeline_mode() -> str:
    """Returns one of: full, prepare, augment, train_od, infer_od, train_ma, infer_ma."""
    options = [
        "Full Pipeline        (prepare + augment + training + inference)",
        "Prepare Data         (chips → split → balance → dataset)",
        "Augment Dataset      (add augmented copies to a prepared dataset)",
        "Train OD Model       (object detection, from a prepared dataset)",
        "OD Inference         (use existing weights on new images)",
        "Train MA Classifier  (multi-attribute, from a prepared dataset)",
        "MA Inference         (classify cropped feature chips)",
    ]
    modes = ["full", "prepare", "augment", "train_od", "infer_od", "train_ma", "infer_ma"]
    idx = prompt_choice("Workflow", options, default=0)
    print_info(f"Selected: [magenta]{options[idx].split('(')[0].strip()}[/magenta]")
    return modes[idx]


def _ask_project_config() -> tuple[str, Path]:
    print_info(f"Enter project configuration (yellow is default):")
    name = prompt_str("Project name", default="ODEON_Project_1")
    out_dir = prompt_path("Output directory", default="./output",
                          must_exist=False, is_dir=False)
    return name, out_dir


def _ask_master_seed() -> int:
    print_info(f"Please suggest a random seed to ensure consistency across runs.")
    master_seed = prompt_int("Master random seed (used for all random operations)",
                             default=42, min_val=0)
    print_info(f"Seed [yellow]{master_seed}[/yellow] will be used across all stages.")
    return master_seed


def _ask_data_import() -> tuple[Path, Path, Path]:
    print_info("Provide paths to your input data.")
    images_dir = prompt_path("Raster images directory (.tif files)",
                             must_exist=True, is_dir=True)
    labels_path = prompt_path("Labels GeoJSON file",
                              must_exist=True, extensions=[".geojson", ".json"])
    classes_path = prompt_path("Classes definition file (.txt, format: class_id class_name)",
                               must_exist=True, extensions=[".txt"])
    return images_dir, labels_path, classes_path


def _ask_attribute_columns(labels_gdf) -> list[str]:
    """Detect boolean-like attribute columns and let the user confirm them."""
    candidates = detect_attribute_columns(labels_gdf)
    if not candidates:
        print_info("No attribute-like columns found in the labels GeoJSON.")
        print_info("You can still annotate attributes later via the 'Train MA "
                   "Classifier' workflow (annotation template export/import).")
        return []

    print_info("Attribute-like columns detected (values 0/1, yes/no, blanks):")
    selected = prompt_multi_choice(
        "Select attribute columns for multi-attribute (MA) classification",
        candidates, defaults=list(range(len(candidates))))
    chosen = [candidates[i] for i in selected]
    if chosen:
        print_success(f"Attributes: {', '.join(chosen)}")
    else:
        print_info("No attributes selected — MA stage can be set up later.")
    return chosen


def _ask_source_image_column(labels_gdf) -> str | None:
    """
    Optionally let the user name the column that records each label's source
    image. When set, chips are cut from that raster (keeps chips aligned to the
    image a feature was digitized on when overlapping rasters are misregistered).
    """
    columns = [c for c in labels_gdf.columns if c != "geometry"]
    if not columns:
        return None
    print_info("If your labels record which raster each feature was digitized "
               "on, chips can be cut from that image (helps with overlapping / "
               "slightly offset rasters).")
    if not prompt_yes_no("Set a source-image column?", default=False):
        return None
    idx = prompt_choice("Source image column", columns, default=0)
    print_success(f"Source image column: {columns[idx]}")
    return columns[idx]


def _ask_chip_config() -> tuple[ChipConfig, NegSamplingConfig]:
    print_section("Chip Settings")
    chip_size = prompt_int("Chip size (pixels)", default=512, min_val=64, max_val=2048)
    default_rand_offset = round(chip_size * 0.5)
    rand_offset = prompt_int("Random offset max (pixels)", default=default_rand_offset, min_val=0, max_val=512)
    nodata_frac = prompt_float("Max nodata fraction (0–1)", default=0.25, min_val=0.0, max_val=1.0)
    print_info("Polygon outlines are saved to the manifest and COCO segmentation "
               "field (labels stay bbox for detection) — for future segmentation work.")
    save_polygons = prompt_yes_no(
        "Save irregular polygon outlines (segmentation) alongside boxes?", default=False)

    print_section("Negative Sampling")
    print_info("We recommend equal numbers of positive and negative chips.")
    neg_count = prompt_int("Number of negative chips", default=100, min_val=0)
    min_dist = prompt_float("Min distance from positives (pixels)", default=1000, min_val=0)
    hard_neg_path = None
    if prompt_yes_no("Provide hard-negative points GeoJSON?", default=False):
        hard_neg_path = prompt_path("Hard-negative GeoJSON path",
                                    must_exist=True, extensions=[".geojson", ".json"])

    chip_cfg = ChipConfig(chip_size=chip_size, rand_offset_max=rand_offset,
                          nodata_max_fraction=nodata_frac,
                          save_polygons=save_polygons)
    neg_cfg = NegSamplingConfig(neg_count=neg_count, min_distance_px=min_dist,
                                hard_negative_gjson_path=hard_neg_path)
    return chip_cfg, neg_cfg


def _ask_split_config() -> SplitConfig:
    while True:
        train_r = prompt_float("Train ratio", default=0.7, min_val=0.0, max_val=1.0)
        val_r = prompt_float("Validation ratio", default=0.2, min_val=0.0, max_val=1.0)
        test_r = round(1.0 - train_r - val_r, 4)
        if test_r < 0:
            print_error(f"Train + Val = {train_r + val_r:.2f} exceeds 1.0. Please re-enter.")
            continue
        print_info(f"Test ratio (auto): [yellow]{test_r:.4f}[/yellow]")
        break
    stratify = prompt_yes_no("Stratify split by class?", default=True)
    return SplitConfig(train_ratio=train_r, val_ratio=val_r,
                       stratify_by_class=stratify, random_seed=42)


def _ask_balance_config() -> BalanceConfig:
    """Multi-choice for balance strategies, then detailed params for selected."""
    strategies = [
        "Weighted loss  (inverse-frequency class weights)",
        "Oversampling   (duplicate minority-class chips)",
        "Undersampling  (remove majority-class chips)",
        "Auto ratio     (automatically determine over/undersample ratios)",
        "Focal loss     (down-weight easy examples via gamma; for YOLO models)",
    ]
    selected = prompt_multi_choice("Select balancing strategies to enable", strategies,
                                   defaults=[])
    weighted_loss = 0 in selected
    do_oversample = 1 in selected
    do_undersample = 2 in selected
    auto_ratio = 3 in selected

    oversample_r = 1.0
    undersample_r = 1.0
    if do_oversample and not auto_ratio:
        oversample_r = prompt_float("Oversample ratio (e.g. 2.0 = double minority count)",
                                    default=2.0, min_val=1.0)
    if do_undersample and not auto_ratio:
        undersample_r = prompt_float("Undersample ratio (e.g. 0.5 = halve majority count)",
                                     default=0.5, min_val=0.0, max_val=1.0)

    fl_gamma = 0.0
    if 4 in selected:
        fl_gamma = prompt_float("Focal loss gamma", default=2.0, min_val=0.0)

    return BalanceConfig(
        weighted_loss=weighted_loss,
        auto_ratio=auto_ratio,
        oversample_ratio=oversample_r,
        undersample_ratio=undersample_r,
        fl_gamma=fl_gamma,
    )


def _ask_augment_config() -> AugmentationConfig:
    """Multi-choice for augmentation transforms, then detailed params for selected."""
    transforms = [
        "Horizontal flip",
        "Vertical flip",
        "Random rotation",
        "Brightness jitter",
        "Contrast jitter",
        "Gaussian noise",
    ]
    selected = prompt_multi_choice("Select augmentation transforms", transforms,
                                   defaults=[0, 1, 3, 4])

    h_flip = 0 in selected
    v_flip = 1 in selected

    rotate = 0.0
    if 2 in selected:
        rotate = prompt_float("Max rotation (degrees)", default=15.0, min_val=0.0, max_val=180.0)

    brightness = 0.0
    if 3 in selected:
        brightness = prompt_float("Brightness jitter factor", default=0.1, min_val=0.0, max_val=1.0)

    contrast = 0.0
    if 4 in selected:
        contrast = prompt_float("Contrast jitter factor", default=0.1, min_val=0.0, max_val=1.0)

    noise = 0.0
    if 5 in selected:
        noise = prompt_float("Gaussian noise std", default=0.02, min_val=0.0, max_val=1.0)

    n_aug = prompt_int("Augmented copies per chip", default=2, min_val=0, max_val=10)

    return AugmentationConfig(
        horizontal_flip=h_flip,
        vertical_flip=v_flip,
        random_rotate_degrees=rotate,
        random_brightness=brightness,
        random_contrast=contrast,
        gaussian_noise_std=noise,
        n_augmentations=n_aug,
    )


def _ask_train_config() -> TrainConfig:
    # Model type
    model_idx = prompt_choice("Model type", model_types, default=0)
    model_type = model_types[model_idx]

    train_kwargs = {"model_type": model_type}

    if model_type == "yolo":
        from models.yolo import get_available_variants
        print_section("YOLO Settings")
        variants = get_available_variants()
        default_vi = variants.index("yolo11m") if "yolo11m" in variants else 0
        vi = prompt_choice("YOLO variant", variants, default=default_vi)
        train_kwargs["yolo_variant"] = variants[vi]
        train_kwargs["pretrained"] = prompt_yes_no("Use pretrained (COCO) weights?", default=True)
        print_info("We recommend the chip and YOLO image sizes.")
        train_kwargs["yolo_img_size"] = prompt_int("YOLO image size", default=512,
                                                   min_val=64, max_val=2048)

    elif model_type == "rtdetr":
        from models.rtdetr import get_available_variants as get_rtdetr_variants
        print_section("RT-DETR Settings")
        variants = get_rtdetr_variants()
        default_vi = variants.index("rtdetr-l") if "rtdetr-l" in variants else 0
        vi = prompt_choice("RT-DETR variant", variants, default=default_vi)
        train_kwargs["rtdetr_variant"] = variants[vi]
        train_kwargs["pretrained"] = prompt_yes_no("Use pretrained (COCO) weights?", default=True)
        train_kwargs["rtdetr_img_size"] = prompt_int("RT-DETR image size", default=640,
                                                     min_val=64, max_val=2048)

    elif model_type == "frcnn":
        from models.frcnn import get_available_variants as get_frcnn_variants
        print_section("Faster R-CNN Settings")
        variants = get_frcnn_variants()
        default_vi = (variants.index("fasterrcnn_resnet50_fpn")
                      if "fasterrcnn_resnet50_fpn" in variants else 0)
        vi = prompt_choice("Faster R-CNN variant", variants, default=default_vi)
        train_kwargs["frcnn_variant"] = variants[vi]
        train_kwargs["pretrained"] = prompt_yes_no("Use pretrained (COCO) weights?", default=True)
        train_kwargs["frcnn_img_size"] = prompt_int("Faster R-CNN image size", default=512,
                                                    min_val=64, max_val=2048)

    elif model_type == "ssd":
        from models.ssd import get_available_variants as get_ssd_variants
        print_section("SSD Settings")
        variants = get_ssd_variants()
        default_vi = (variants.index("ssd300_vgg16")
                      if "ssd300_vgg16" in variants else 0)
        vi = prompt_choice("SSD variant", variants, default=default_vi)
        train_kwargs["ssd_variant"] = variants[vi]
        train_kwargs["pretrained"] = prompt_yes_no("Use pretrained (COCO) weights?", default=True)
        train_kwargs["ssd_img_size"] = prompt_int("SSD image size", default=512,
                                                  min_val=64, max_val=2048)

    print_section("Hyperparameters")
    train_kwargs["epochs"] = prompt_int("Epochs", default=300, min_val=1)
    train_kwargs["batch_size"] = prompt_int("Batch size", default=-1, min_val=-1)
    train_kwargs["learning_rate"] = prompt_float("Learning rate", default=0.001, min_val=0.0)

    optimizers = ["AdamW", "SGD", "Adam"]
    opt_idx = prompt_choice("Optimizer", optimizers, default=0)
    train_kwargs["optimizer"] = optimizers[opt_idx]

    train_kwargs["patience"] = prompt_int("Early stopping patience", default=10, min_val=1)
    train_kwargs["iou_threshold"] = prompt_float("IoU threshold", default=0.5,
                                                  min_val=0.0, max_val=1.0)
    train_kwargs["weight_decay"] = prompt_float("Weight decay", default=0.0, min_val=0.0)
    train_kwargs["dropout"] = prompt_float("Dropout", default=0.0, min_val=0.0, max_val=1.0)
    train_kwargs["num_workers"] = prompt_int("Dataloader workers", default=4, min_val=0)
    train_kwargs["random_seed"] = 42                # This default value can be overwritten by the master seed
    train_kwargs["resume_checkpoint"] = prompt_str(
        "Warm-start from checkpoint (.pt path, blank = start fresh)", default="")

    return TrainConfig(**train_kwargs)


def _ask_ma_train_config() -> MATrainConfig:
    from models.ma_classifier import get_available_backbones
    print_section("MA Classifier Settings")
    backbones = get_available_backbones()
    bi = prompt_choice("Backbone", backbones, default=0)
    pretrained = prompt_yes_no("Use pretrained (ImageNet) weights?", default=True)
    img_size = prompt_int("Crop image size", default=224, min_val=64, max_val=1024)
    crop_margin = prompt_float("Context margin around each feature (fraction of bbox size per side)",
                               default=0.5, min_val=0.0, max_val=3.0)
    use_aug = prompt_yes_no("Also train on augmented chips?", default=True)

    print_section("Hyperparameters")
    epochs = prompt_int("Epochs", default=100, min_val=1)
    batch_size = prompt_int("Batch size", default=32, min_val=1)
    learning_rate = prompt_float("Learning rate", default=0.0001, min_val=0.0)
    optimizers = ["AdamW", "SGD", "Adam"]
    opt_idx = prompt_choice("Optimizer", optimizers, default=0)
    patience = prompt_int("Early stopping patience", default=10, min_val=1)
    weight_decay = prompt_float("Weight decay", default=0.0, min_val=0.0)
    num_workers = prompt_int("Dataloader workers", default=4, min_val=0)
    resume_checkpoint = prompt_str(
        "Warm-start from checkpoint (.pt path, blank = start fresh)", default="")

    return MATrainConfig(
        backbone=backbones[bi],
        img_size=img_size,
        crop_margin=crop_margin,
        use_augmented_chips=use_aug,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        optimizer=optimizers[opt_idx],
        patience=patience,
        num_workers=num_workers,
        pretrained=pretrained,
        resume_checkpoint=resume_checkpoint,
    )


def _ask_inference_config(weights_default: Path = None) -> tuple[InferenceConfig, Path, Path]:
    """
    Prompt for inference settings.
    If weights_default is provided, offer it as the default; otherwise ask for path.
    Returns (InferenceConfig, weights_path, images_dir).
    """
    if weights_default and weights_default.exists():
        print_info(f"Trained weights found: [yellow]{weights_default}[/yellow]")
        if prompt_yes_no("Use these weights?", default=True):
            weights_path = weights_default
        else:
            weights_path = prompt_path("Weights file (.pt)", must_exist=True, extensions=[".pt"])
    else:
        weights_path = prompt_path("Weights file (.pt)", must_exist=True, extensions=[".pt"])

    images_dir = prompt_path("Images directory for inference",
                             must_exist=True, is_dir=True)

    print_section("Inference Parameters")
    tile_size = prompt_int("Tile size (pixels)", default=512, min_val=64, max_val=2048)
    overlap = prompt_float("Tile overlap (0–0.5)", default=0.1, min_val=0.0, max_val=0.5)
    conf = prompt_float("Confidence threshold (0–1)", default=0.5, min_val=0.0, max_val=1.0)
    nms_iou = prompt_float("NMS IoU threshold (0–1)", default=0.3, min_val=0.0, max_val=1.0)
    batch_size = prompt_int("Batch size", default=8, min_val=-1)

    inf_cfg = InferenceConfig(batch_size=batch_size, tile_size=tile_size,
                              overlap=overlap, confidence_threshold=conf,
                              nms_iou_threshold=nms_iou)
    return inf_cfg, weights_path, images_dir


def _ask_export_config() -> dict:
    options = ["GeoJSON (.geojson)", "CSV (.csv)", "Visualization (PNG)"]
    selected = prompt_multi_choice("Export formats", options, defaults=[0, 1, 2])
    return {
        "geojson": 0 in selected,
        "csv": 1 in selected,
        "visualization": 2 in selected,
    }


# ═════════════════════════════════════════════════════════════════════════════
#  Reusable workflow stages
# ═════════════════════════════════════════════════════════════════════════════

def run_prepare(proj_cfg: ProjConfig, master_seed: int, step):
    """
    Data preparation: import → chips → split → balance → augment & format.
    Writes a model-agnostic prepared dataset (YOLO labels + data.yaml, COCO
    annotations, dataset manifest) so any OD model and the MA stage can train
    from it later without regenerating chips.
    Returns (prepared_dir, manifest, classes).
    """
    # ── Data Import ──────────────────────────────────────────────────────────
    step("Data Import")
    images_dir, labels_path, classes_path = _ask_data_import()

    def _load_data():
        imgs = read_all_images(images_dir)
        lbls = read_geojson(labels_path)
        cls = parse_classes_file(classes_path)
        lbls = reproject_to_crs(lbls, imgs[0].crs_epsg)
        return imgs, lbls, cls

    images_src, labels_gdf, classes = _run_stage("Data Import", _load_data)
    labels_gdf = labels_gdf.reset_index(drop=True)      # row index == feature_id
    print_success(f"Loaded {len(images_src)} images, {len(labels_gdf)} labels, {len(classes)} classes")
    for c in classes:
        print_step(f"Class {c.class_id}: {c.class_name}")

    # Attribute columns for the MA stage (may be empty)
    attribute_columns = _ask_attribute_columns(labels_gdf)

    # Optional per-label source image (raster each feature was digitized on)
    source_image_column = _ask_source_image_column(labels_gdf)

    # ── Chip Generation ──────────────────────────────────────────────────────
    step("Chip Generation")
    chip_cfg, neg_cfg = _ask_chip_config()
    chip_cfg.random_seed = master_seed

    proceed = confirm_and_proceed("Chip Generation", {
        "Chip size": f"{chip_cfg.chip_size}px",
        "Random offset max": f"{chip_cfg.rand_offset_max}px",
        "Max nodata fraction": str(chip_cfg.nodata_max_fraction),
        "Save polygons (segmentation)": "Yes" if chip_cfg.save_polygons else "No",
        "Negative chip count": str(neg_cfg.neg_count),
        "Min distance from pos": f"{neg_cfg.min_distance_px}px",
        "Hard negatives": str(neg_cfg.hard_negative_gjson_path or "None"),
    })
    if not proceed:
        chip_cfg, neg_cfg = _ask_chip_config()

    def _generate_chips():
        print_step("Extracting positive chips...")
        t0 = time.time()
        pos = extract_positive_chips(
            labels_gdf=labels_gdf, images_src=images_src, chip_cfg=chip_cfg,
            pos_output_dir=proj_cfg.pos_chips_dir, model_type="yolo",
            source_image_column=source_image_column,
        )
        print_info(f"Created {len(pos)} positive chips ({_fmt_time(time.time() - t0)})")

        print_step("Extracting negative chips...")
        t1 = time.time()
        pos_centers = [(c.center_geo[0], c.center_geo[1]) for c in pos]
        neg = extract_neg_centers(
            neg_cfg=neg_cfg, images_src=images_src, chip_cfg=chip_cfg,
            neg_output_dir=proj_cfg.neg_chips_dir, pos_centers=pos_centers,
            seed=master_seed,
        )
        print_info(f"Created {len(neg)} negative chips ({_fmt_time(time.time() - t1)})")
        return pos + neg

    t0 = time.time()
    all_chips = _run_stage("Chip Generation", _generate_chips)
    print_success(f"Total chips: {len(all_chips)} ({_fmt_time(time.time() - t0)})")

    # ── Data Split ───────────────────────────────────────────────────────────
    step("Data Split")
    split_cfg = _ask_split_config()
    split_cfg.random_seed = master_seed

    split_chips = _run_stage("Data Split", split_dataset, all_chips, split_cfg)
    counts = Counter(c.data_split for c in split_chips)
    print_success(
        f"Split: train={counts.get('train', 0)}, "
        f"val={counts.get('val', 0)}, test={counts.get('test', 0)}"
    )

    # ── Class Balancing ──────────────────────────────────────────────────────
    step("Class Balancing")
    bal_cfg = _ask_balance_config()

    balanced_chips = _run_stage("Class Balancing", balance_chips_pipeline,
                                split_chips, bal_cfg, classes, master_seed)
    bal_counts = Counter(c.data_split for c in balanced_chips)
    print_success(
        f"After balancing: train={bal_counts.get('train', 0)}, "
        f"val={bal_counts.get('val', 0)}, test={bal_counts.get('test', 0)}"
    )

    # ── Data Formatting ──────────────────────────────────────────────────────
    step("Data Formatting")

    def _format_dataset():
        print_step("Formatting prepared dataset (YOLO + COCO, model-agnostic)...")
        prep_dir = create_prepared_dirs(proj_cfg.prepared_dir)
        format_yolo(balanced_chips, prep_dir)
        write_data_yaml(
            prepared_out_dir=prep_dir,
            classes=classes,
            train_path=prep_dir / "train" / "images",
            val_path=prep_dir / "val" / "images",
            test_path=prep_dir / "test" / "images",
        )

        for split in ("train", "val", "test"):
            n_img = len(list((prep_dir / split / "images").glob("*.png")))
            n_lbl = len(list((prep_dir / split / "labels").glob("*.txt")))
            print_step(f"{split}: {n_img} images, {n_lbl} labels")

        # Original chips only — augmentation is a separate step, run after the
        # chips have been reviewed/edited (attributes ride along for the MA stage).
        manifest = build_manifest(
            chips=balanced_chips,
            classes=classes,
            attribute_names=attribute_columns,
            features=build_feature_table(labels_gdf, attribute_columns,
                                         source_image_column=source_image_column),
            configs={
                "chip": chip_cfg, "negative_sampling": neg_cfg,
                "split": split_cfg, "balance": bal_cfg,
            },
            master_seed=master_seed,
            version=ODEON_VERSION,
        )

        print_step("Converting labels to COCO format...")
        yolo_to_coco(prep_dir, classes, manifest)

        manifest_path = write_manifest(manifest, prep_dir)
        print_step(f"Dataset manifest → {manifest_path}")
        return prep_dir, manifest

    prep_dir, manifest = _run_stage("Data Formatting", _format_dataset)
    print_success(f"Prepared dataset ready: {prep_dir}")
    print_info("This dataset can be reused by the training workflows without "
               "regenerating chips.")
    return prep_dir, manifest, classes


def run_augment(prepared_dir: Path, manifest: dict, classes: list, step) -> dict:
    """
    Augmentation stage: (re)generate augmented training chips for a prepared
    dataset, in place. Idempotent — clears previous augmentations and reads
    labels (boxes + polygons) from the manifest, so it can be run after chip
    edits. Rebuilds COCO and rewrites the manifest. Returns the updated manifest.
    """
    from dataclasses import asdict

    step("Augmentation")
    aug_cfg = _ask_augment_config()
    aug_cfg.random_seed = manifest.get("master_seed", 42)

    def _augment():
        print_step("Augmenting training data (idempotent; reads current labels)...")
        n_aug = augment_training_data(prepared_dir, aug_cfg, manifest)
        n_train = sum(1 for c in manifest["chips"] if c["split"] == "train")
        print_info(f"Created {n_aug} augmented chips ({n_train} total train chips)")
        manifest.setdefault("configs", {})["augmentation"] = asdict(aug_cfg)
        print_step("Rebuilding COCO annotations...")
        yolo_to_coco(prepared_dir, classes, manifest)
        write_manifest(manifest, prepared_dir)
        return manifest

    result = _run_stage("Augmentation", _augment)
    print_success("Augmentation complete.")
    return result


def _ask_prepared_dir(proj_cfg: ProjConfig) -> tuple[Path, dict]:
    """Prompt for a prepared dataset directory and load its manifest."""
    default = str(proj_cfg.prepared_dir) if proj_cfg.prepared_dir.exists() else ""
    prepared_dir = prompt_path("Prepared dataset directory", default=default,
                               must_exist=True, is_dir=True)
    manifest = _run_stage("Load dataset manifest", load_manifest, prepared_dir)

    counts = Counter(c["split"] for c in manifest["chips"])
    n_aug = sum(1 for c in manifest["chips"] if c["augmented_from"])
    print_success(
        f"Dataset: train={counts.get('train', 0)} (incl. {n_aug} augmented), "
        f"val={counts.get('val', 0)}, test={counts.get('test', 0)} chips"
    )
    print_info(f"Classes: " + ", ".join(c["class_name"] for c in manifest["classes"]))
    if manifest["attributes"]:
        print_info(f"Attributes: {', '.join(manifest['attributes'])}")
    return Path(prepared_dir), manifest


def run_od_training(proj_cfg: ProjConfig, prepared_dir: Path, manifest: dict,
                    step) -> tuple[Path, str]:
    """OD training on an existing prepared dataset. Returns (weights, model_type)."""
    step("OD Training")
    master_seed = manifest.get("master_seed", 42)

    train_cfg = _ask_train_config()
    train_cfg.random_seed = master_seed

    proceed = confirm_and_proceed("Training Configuration", {
        "Model": f"{train_cfg.model_type} / {variant_of(train_cfg)}",
        "Pretrained": str(train_cfg.pretrained),
        "Epochs": str(train_cfg.epochs),
        "Batch size": str(train_cfg.batch_size),
        "Learning rate": str(train_cfg.learning_rate),
        "Optimizer": train_cfg.optimizer,
        "Patience": str(train_cfg.patience),
        "IoU threshold": str(train_cfg.iou_threshold),
        **({"Warm-start from": train_cfg.resume_checkpoint}
           if train_cfg.resume_checkpoint else {}),
    })
    if not proceed:
        train_cfg = _ask_train_config()
        train_cfg.random_seed = master_seed

    device = get_device()
    print_info(f"Device: [magenta]{device}[/magenta]")

    # Ultralytics models train from data.yaml; torchvision models from the
    # prepared dir itself (COCO annotations.json inside).
    if train_cfg.model_type in ("yolo", "rtdetr"):
        data_arg = prepared_dir / "data.yaml"
    else:
        data_arg = prepared_dir

    t0 = time.time()
    best_weights = _run_stage("Training", train, data_arg, train_cfg, proj_cfg, device)
    print_success(f"Training complete in {_fmt_time(time.time() - t0)}")
    print_success(f"Best weights: {best_weights}")
    return best_weights, train_cfg.model_type


def _train_ma_from_prepared(proj_cfg: ProjConfig, prepared_dir: Path,
                            manifest: dict) -> Path:
    """Prompt MA training config and train. Manifest must have attributes."""
    ma_cfg = _ask_ma_train_config()
    ma_cfg.random_seed = manifest.get("master_seed", 42)

    proceed = confirm_and_proceed("MA Training Configuration", {
        "Backbone": ma_cfg.backbone,
        "Pretrained": str(ma_cfg.pretrained),
        "Attributes": ", ".join(manifest["attributes"]),
        "Crop margin": str(ma_cfg.crop_margin),
        "Use augmented chips": str(ma_cfg.use_augmented_chips),
        "Epochs": str(ma_cfg.epochs),
        "Batch size": str(ma_cfg.batch_size),
        "Learning rate": str(ma_cfg.learning_rate),
        "Optimizer": ma_cfg.optimizer,
        **({"Warm-start from": ma_cfg.resume_checkpoint}
           if ma_cfg.resume_checkpoint else {}),
    })
    if not proceed:
        ma_cfg = _ask_ma_train_config()
        ma_cfg.random_seed = manifest.get("master_seed", 42)

    device = get_device()
    print_info(f"Device: [magenta]{device}[/magenta]")

    t0 = time.time()
    ma_weights = _run_stage("MA Training", train_ma_classifier,
                            prepared_dir, ma_cfg, proj_cfg, device)
    print_success(f"MA training complete in {_fmt_time(time.time() - t0)}")
    print_success(f"MA weights: {ma_weights}")
    return ma_weights


def _classify_and_attach(results, ma_weights: Path, crops_dir: Path,
                         device) -> None:
    """
    Full-pipeline MA hookup: export crops for all detections, classify them,
    and attach {attribute: probability} to each PredictionResult in-place.
    """
    bundle_meta = torch.load(str(ma_weights), map_location="cpu")
    crop_margin = bundle_meta.get("crop_margin", 0.5)
    del bundle_meta

    print_step(f"Exporting detection crops (margin {crop_margin}) → {crops_dir}")
    n_crops = _export_crops_for_results(results, crops_dir, crop_margin)
    if n_crops == 0:
        print_warning("No detection crops to classify.")
        return

    print_step(f"Classifying {n_crops} crops with the MA model...")
    ma_inf_cfg = MAInferenceConfig()
    csv_path, probs, attr_names = classify_crops(crops_dir, ma_weights,
                                                 ma_inf_cfg, device)
    print_step(f"MA predictions → {csv_path}")

    for img_meta, preds in results:
        stem = img_meta.path.stem
        for pred in preds:
            pred.attributes = probs.get(crop_name(stem, pred.pred_id))
    print_success(f"Attributes attached ({', '.join(attr_names)}).")


# ═════════════════════════════════════════════════════════════════════════════
#  Workflows
# ═════════════════════════════════════════════════════════════════════════════

def run_full_pipeline():
    step = _make_stepper(12)

    # ── Project Configuration ────────────────────────────────────────────────
    step("Project Configuration")
    name, output_dir = _ask_project_config()
    proj_cfg = _build_proj_config(name, output_dir)
    print_success(f"Project: [magenta]{proj_cfg.project_dir}[/magenta]")

    # ── Directory Creation ───────────────────────────────────────────────────
    step("Directory Setup")
    _create_project_dirs(proj_cfg, full=True)
    master_seed = _ask_master_seed()

    # ── Prepare (Data Import → Chips → Split → Balance → Format) ─────────────
    prep_dir, manifest, classes = run_prepare(proj_cfg, master_seed, step)

    # ── Augmentation (auto in the full pipeline; a separate step elsewhere) ──
    manifest = run_augment(prep_dir, manifest, classes, step)

    # ── OD Training ──────────────────────────────────────────────────────────
    best_weights, model_type = run_od_training(proj_cfg, prep_dir, manifest, step)

    # ── MA Training ──────────────────────────────────────────────────────────
    step("MA Training  (multi-attribute classifier)")
    ma_weights = None
    if manifest["attributes"]:
        if prompt_yes_no("Train the multi-attribute (MA) classifier now?", default=True):
            ma_weights = _train_ma_from_prepared(proj_cfg, prep_dir, manifest)
    else:
        print_info("This dataset has no attributes — skipping MA training.")
        print_info("Annotate attributes later via the 'Train MA Classifier' "
                   "workflow (template export/import).")

    # ── Prediction / Inference ───────────────────────────────────────────────
    step("Prediction / Inference")
    inf_cfg, weights_path, inf_images_dir = _ask_inference_config(
        weights_default=proj_cfg.weights_dir / "best.pt",
    )
    device = get_device()
    print_info(f"Device: [magenta]{device}[/magenta]")

    inf_images = _run_stage("Load inference images", read_all_images, inf_images_dir)
    print_info(f"Running inference on {len(inf_images)} image(s)")

    t0 = time.time()
    results = _run_stage("Inference", _run_inference_loop,
                         inf_images, weights_path, inf_cfg, device, model_type)
    total_dets = sum(len(preds) for _, preds in results)
    print_success(f"Inference complete: {total_dets} detections ({_fmt_time(time.time() - t0)})")

    # MA classification of the detections (when an MA model exists)
    ma_weights = ma_weights or (proj_cfg.weights_dir / MA_WEIGHTS_NAME)
    if Path(ma_weights).exists() and total_dets > 0:
        if prompt_yes_no("Classify attributes on these detections (MA stage)?", default=True):
            _run_stage("MA Classification", _classify_and_attach,
                       results, Path(ma_weights), proj_cfg.pred_dir / "crops", device)

    # ── Export & Visualization ───────────────────────────────────────────────
    step("Export & Visualization")
    export_cfg = _ask_export_config()

    _run_stage("Export", _run_export, results, export_cfg, proj_cfg.pred_dir)
    print_success("All exports complete.")
    print_completion_banner(proj_cfg.pred_dir)


def run_prepare_pipeline():
    step = _make_stepper(7)

    step("Project Configuration")
    name, output_dir = _ask_project_config()
    proj_cfg = _build_proj_config(name, output_dir)
    print_success(f"Project: [magenta]{proj_cfg.project_dir}[/magenta]")

    step("Directory Setup")
    _create_project_dirs(proj_cfg, full=True)
    master_seed = _ask_master_seed()

    prep_dir, manifest, _ = run_prepare(proj_cfg, master_seed, step)

    print_success("Data preparation complete.")
    print_info("Review/edit chips in the web app, then run the 'Augment Dataset' "
               "workflow before training.")
    print_info(f"Prepared dataset: [yellow]{prep_dir}[/yellow]")
    print_completion_banner(prep_dir)


def run_augment_pipeline():
    step = _make_stepper(3)

    step("Project Configuration")
    name, output_dir = _ask_project_config()
    proj_cfg = _build_proj_config(name, output_dir)
    print_success(f"Project: [magenta]{proj_cfg.project_dir}[/magenta]")
    _create_project_dirs(proj_cfg, full=True)

    step("Dataset Selection")
    print_info("Select the prepared dataset to augment (created by 'Prepare Data').")
    prepared_dir, manifest = _ask_prepared_dir(proj_cfg)
    classes = classes_from_manifest(manifest)

    run_augment(prepared_dir, manifest, classes, step)
    print_success("Augmented dataset ready for training.")
    print_completion_banner(prepared_dir)


def run_od_training_pipeline():
    step = _make_stepper(3)

    step("Project Configuration")
    name, output_dir = _ask_project_config()
    proj_cfg = _build_proj_config(name, output_dir)
    print_success(f"Project: [magenta]{proj_cfg.project_dir}[/magenta]")
    _create_project_dirs(proj_cfg, full=True)

    step("Dataset Selection")
    print_info("Select the prepared dataset to train on (created by 'Prepare Data').")
    prepared_dir, manifest = _ask_prepared_dir(proj_cfg)

    best_weights, _ = run_od_training(proj_cfg, prepared_dir, manifest, step)
    print_completion_banner(best_weights.parent)


def run_od_inference_pipeline():
    step = _make_stepper(4)

    # ── Project Configuration ────────────────────────────────────────────────
    step("Project Configuration")
    name, output_dir = _ask_project_config()
    proj_cfg = _build_proj_config(name, output_dir)
    print_success(f"Project: [magenta]{proj_cfg.project_dir}[/magenta]")

    # Create only the predictions directory
    _create_project_dirs(proj_cfg, full=False)

    # ── Inference Setup ──────────────────────────────────────────────────────
    step("Inference Setup")
    print_info("Provide paths and model info for OD inference.")
    model_idx = prompt_choice("Model type (must match your weights)", model_types, default=0)
    model_type = model_types[model_idx]
    weights_path = prompt_path("Weights file (.pt)", must_exist=True, extensions=[".pt"])
    inf_images_dir = prompt_path("Images directory for inference", must_exist=True, is_dir=True)
    classes_path = prompt_path("Classes definition file (.txt)", must_exist=True, extensions=[".txt"])

    classes = _run_stage("Load classes", parse_classes_file, classes_path)
    inf_images = _run_stage("Load images", read_all_images, inf_images_dir)
    print_success(f"Loaded {len(classes)} classes, {len(inf_images)} images")

    device = get_device()
    print_info(f"Device: [magenta]{device}[/magenta]")

    # ── Prediction / Inference ───────────────────────────────────────────────
    step("Prediction / Inference")
    print_section("Inference Parameters")
    tile_size = prompt_int("Tile size (pixels)", default=512, min_val=64, max_val=2048)
    overlap = prompt_float("Tile overlap (0–0.5)", default=0.1, min_val=0.0, max_val=0.5)
    conf = prompt_float("Confidence threshold (0–1)", default=0.5, min_val=0.0, max_val=1.0)
    nms_iou = prompt_float("NMS IoU threshold (0–1)", default=0.3, min_val=0.0, max_val=1.0)
    batch_size = prompt_int("Batch size", default=8, min_val=-1)

    inf_cfg = InferenceConfig(batch_size=batch_size, tile_size=tile_size,
                              overlap=overlap, confidence_threshold=conf,
                              nms_iou_threshold=nms_iou)

    proceed = confirm_and_proceed("Inference Configuration", {
        "Model type": model_type,
        "Weights": str(weights_path),
        "Images": str(inf_images_dir),
        "Tile size": f"{tile_size}px",
        "Overlap": str(overlap),
        "Confidence": str(conf),
        "NMS IoU": str(nms_iou),
        "Batch size": str(batch_size),
    })
    if not proceed:
        # Quick re-prompt for parameters only (paths already validated)
        tile_size = prompt_int("Tile size (pixels)", default=tile_size, min_val=64, max_val=2048)
        overlap = prompt_float("Tile overlap", default=overlap, min_val=0.0, max_val=0.5)
        conf = prompt_float("Confidence threshold", default=conf, min_val=0.0, max_val=1.0)
        nms_iou = prompt_float("NMS IoU threshold", default=nms_iou, min_val=0.0, max_val=1.0)
        batch_size = prompt_int("Batch size", default=batch_size, min_val=-1)
        inf_cfg = InferenceConfig(batch_size=batch_size, tile_size=tile_size,
                                  overlap=overlap, confidence_threshold=conf,
                                  nms_iou_threshold=nms_iou)

    t0 = time.time()
    results = _run_stage("Inference", _run_inference_loop,
                         inf_images, weights_path, inf_cfg, device, model_type)
    total_dets = sum(len(preds) for _, preds in results)
    print_success(f"Inference complete: {total_dets} detections ({_fmt_time(time.time() - t0)})")

    # Optional detection-crop export: the bridge to MA inference
    if total_dets > 0 and prompt_yes_no(
            "Export detection crops (inputs for the MA-inference workflow)?", default=False):
        crops_dir = prompt_path("Crops output directory",
                                default=str(proj_cfg.pred_dir / "crops"),
                                must_exist=False, is_dir=False)
        crop_margin = prompt_float("Context margin (fraction of bbox size per side)",
                                   default=0.5, min_val=0.0, max_val=3.0)
        n = _run_stage("Crop Export", _export_crops_for_results,
                       results, Path(crops_dir), crop_margin)
        print_success(f"Exported {n} crops + crops_index.csv → {crops_dir}")
        print_info("Run the 'MA Inference' workflow on this directory to "
                   "classify attributes.")

    # ── Export & Visualization ───────────────────────────────────────────────
    step("Export & Visualization")
    export_cfg = _ask_export_config()

    _run_stage("Export", _run_export, results, export_cfg, proj_cfg.pred_dir)
    print_success("All exports complete.")
    print_completion_banner(proj_cfg.pred_dir)


def run_ma_training_pipeline():
    step = _make_stepper(3)

    step("Project Configuration")
    name, output_dir = _ask_project_config()
    proj_cfg = _build_proj_config(name, output_dir)
    print_success(f"Project: [magenta]{proj_cfg.project_dir}[/magenta]")
    _create_project_dirs(proj_cfg, full=True)

    step("Dataset & Attributes")
    print_info("Select the prepared dataset holding the feature chips.")
    prepared_dir, manifest = _ask_prepared_dir(proj_cfg)

    # Optionally merge a filled annotation CSV (required when the dataset has
    # no attributes; also useful to update/extend existing ones).
    default_csv = prepared_dir / "ma_annotation" / "ma_annotations.csv"
    if prompt_yes_no("Import a filled annotation CSV (ma_annotations.csv)?",
                     default=not manifest["attributes"] and default_csv.exists()):
        csv_path = prompt_path("Annotation CSV path", default=str(default_csv),
                               must_exist=True, extensions=[".csv"])
        def _import():
            names, n_cells = import_annotation_csv(manifest, csv_path)
            write_manifest(manifest, prepared_dir)
            return names, n_cells
        names, n_cells = _run_stage("Import annotations", _import)
        print_success(f"Imported {n_cells} labeled cells for attributes: {', '.join(names)}")

    if not manifest["attributes"]:
        print_warning("This dataset has no attributes yet.")
        if prompt_yes_no("Export an annotation template (CSV + crop thumbnails) to fill in?",
                         default=True):
            raw = prompt_str("Attribute names (comma-separated)",
                             default="architecture,erosion_gully,truncation,holloway")
            attr_names = [s.strip() for s in raw.split(",") if s.strip()]
            csv_path, n_features = _run_stage(
                "Export annotation template",
                export_annotation_template, prepared_dir, manifest, attr_names)
            print_success(f"Template for {n_features} features → {csv_path}")
            print_info("Fill the attribute cells (1/0, yes/no; blank = unknown) "
                       "in Excel/QGIS, then re-run this workflow and import the CSV.")
        return

    step("MA Training")
    ma_weights = _train_ma_from_prepared(proj_cfg, prepared_dir, manifest)
    print_completion_banner(ma_weights.parent)


def run_ma_inference_pipeline():
    step = _make_stepper(2)

    # ── Inputs ───────────────────────────────────────────────────────────────
    step("MA Inference Setup")
    print_info("Classify attributes on cropped feature chips (from the OD "
               "crop export, or any folder of feature crops).")
    crops_dir = prompt_path("Crops directory (.png files)", must_exist=True, is_dir=True)
    weights_path = prompt_path("MA weights file (ma_best.pt)", must_exist=True,
                               extensions=[".pt"])
    threshold = prompt_float("Decision threshold (0–1)", default=0.5,
                             min_val=0.0, max_val=1.0)
    batch_size = prompt_int("Batch size", default=32, min_val=1)
    ma_inf_cfg = MAInferenceConfig(batch_size=batch_size, decision_threshold=threshold)

    device = get_device()
    print_info(f"Device: [magenta]{device}[/magenta]")

    # ── Classification & Export ──────────────────────────────────────────────
    step("Classification & Export")
    t0 = time.time()
    csv_path, results, attr_names = _run_stage(
        "MA Classification", classify_crops, crops_dir, weights_path,
        ma_inf_cfg, device)
    print_success(f"Classified {len(results)} crops for attributes: "
                  f"{', '.join(attr_names)} ({_fmt_time(time.time() - t0)})")
    print_step(f"CSV → {csv_path}")

    geojson_path = _run_stage("GeoJSON merge", merge_attributes_to_geojson,
                              crops_dir, results)
    if geojson_path:
        print_step(f"GeoJSON (detections + attributes) → {geojson_path}")
    else:
        print_info("No crops_index.csv found — skipped the geo-referenced "
                   "GeoJSON (crops folder was not produced by the OD crop export).")

    print_completion_banner(Path(crops_dir))


# ═════════════════════════════════════════════════════════════════════════════
#  Entry Point
# ═════════════════════════════════════════════════════════════════════════════

def main():
    try:
        print_welcome_banner(software_version=ODEON_VERSION, author_name=author_name)
        mode = _ask_pipeline_mode()

        # Check for CUDA
        console.print(f"\n  PyTorch version: {torch.__version__}")
        console.print(f"    CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print_info("Using GPU...")

        workflows = {
            "full": run_full_pipeline,
            "prepare": run_prepare_pipeline,
            "augment": run_augment_pipeline,
            "train_od": run_od_training_pipeline,
            "infer_od": run_od_inference_pipeline,
            "train_ma": run_ma_training_pipeline,
            "infer_ma": run_ma_inference_pipeline,
        }
        workflows[mode]()

    except KeyboardInterrupt:
        console.print("\n\n  [yellow]⚠ Pipeline interrupted. Thank you for using ODEON.[/yellow]\n")
        print_info("Remember: ODEON cannot replace human analysts.")
        sys.exit(1)


if __name__ == "__main__":
    main()
