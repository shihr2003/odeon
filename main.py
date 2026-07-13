"""
ODEON — an Object Detection on Earth Observation for aNtiquity pipeline
Main entry points (2 - full pipeline and inference only) and pipeline orchestration.
Author: Casey Shi

TO DO: add auto focal loss gamma value function; add training-only pipeline.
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
)
from cli.prompt import (
    console, print_header, print_section, print_success, print_error,
    print_warning, print_info, print_step, print_welcome_banner,
    print_completion_banner, prompt_str, prompt_int, prompt_float,
    prompt_path, prompt_yes_no, prompt_choice, prompt_multi_choice,
    display_summary, confirm_and_proceed,
)
from data_io.raster import read_all_images
from data_io.vector import read_geojson, parse_classes_file, reproject_to_crs
from data_io.export import pred_to_geodf, export_geojson, export_csv, visualization
from tiling.positive import extract_positive_chips
from tiling.negative import extract_neg_centers
from data.prepare import create_prepared_dirs, split_dataset, format_yolo, write_data_yaml
from data.coco import yolo_to_coco
from data.balance import balance_chips_pipeline
from data.augment import augment_training_data
from sanity_check import visualize_sample_chips
from train.trainer import train, variant_of
from inference.predict import predict_tiles
from inference.postprocess import filter_by_confidence, merge_chip_predictions, apply_nms
from utils.device import get_device

# Define version specifics
model_types = ["yolo", "rtdetr", "frcnn", "SSD (under development)"]
ODEON_VERSION = "0.2.00"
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


def _format_for_model(model_type: str, chips, prep_dir: Path, classes) -> Path:
    """
    Format the prepared dataset for a specific model type.
    Returns the path to the model-specific config file (e.g. data.yaml for YOLO).
    Extensible: add elif branches for future model types.
    """
    if model_type in ("yolo", "rtdetr"):
        format_yolo(chips, prep_dir)
        return write_data_yaml(
            prepared_out_dir=prep_dir,
            classes=classes,
            train_path=prep_dir / "train" / "images",
            val_path=prep_dir / "val" / "images",
            test_path=prep_dir / "test" / "images",
        )
    elif model_type == "frcnn":
        # Faster R-CNN reuses the YOLO on-disk layout (so augmentation still works);
        # the COCO annotations.json files are written afterwards (post-augmentation)
        # by yolo_to_coco(). The prepared dir itself is the "config path".
        format_yolo(chips, prep_dir)
        return prep_dir
    else:
        raise ValueError(
            f"Unsupported model type for formatting: '{model_type}'. "
            f"Currently supported: 'yolo', 'rtdetr', 'frcnn'"
        )


# ── Shared pipeline stages (used by both full and inference-only) ────────────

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


# ═════════════════════════════════════════════════════════════════════════════
#  Stage-specific prompting (called inline from run_* functions)
# ═════════════════════════════════════════════════════════════════════════════

def _ask_pipeline_mode() -> str:
    """Returns 'full' or 'inference'."""
    idx = prompt_choice(
        "Pipeline mode",
        ["Full Pipeline  (preparation + training + inference)",
         "Inference Only  (use existing weights)"],
        default=0,
    )
    mode = "full" if idx == 0 else "inference"
    print_info(f"Selected: [magenta]{'Full Pipeline' if mode == 'full' else 'Inference Only'}[/magenta]")
    return mode


def _ask_project_config() -> tuple[str, Path]:
    print_info(f"Enter project configuration (yellow is default):")
    name = prompt_str("Project name", default="ODEON_Project_1")
    out_dir = prompt_path("Output directory", default="./output",
                          must_exist=False, is_dir=False)
    return name, out_dir


def _ask_data_import() -> tuple[Path, Path, Path]:
    print_info("Provide paths to your input data.")
    images_dir = prompt_path("Raster images directory (.tif files)",
                             must_exist=True, is_dir=True)
    labels_path = prompt_path("Labels GeoJSON file",
                              must_exist=True, extensions=[".geojson", ".json"])
    classes_path = prompt_path("Classes definition file (.txt, format: class_id class_name)",
                               must_exist=True, extensions=[".txt"])
    return images_dir, labels_path, classes_path


def _ask_chip_config() -> tuple[ChipConfig, NegSamplingConfig]:
    print_section("Chip Settings")
    chip_size = prompt_int("Chip size (pixels)", default=512, min_val=64, max_val=2048)
    default_rand_offset = round(chip_size * 0.5)
    rand_offset = prompt_int("Random offset max (pixels)", default=default_rand_offset, min_val=0, max_val=512)
    nodata_frac = prompt_float("Max nodata fraction (0–1)", default=0.25, min_val=0.0, max_val=1.0)

    print_section("Negative Sampling")
    print_info("We recommend equal numbers of positive and negative chips.")
    neg_count = prompt_int("Number of negative chips", default=100, min_val=0)
    min_dist = prompt_float("Min distance from positives (pixels)", default=1000, min_val=0)
    hard_neg_path = None
    if prompt_yes_no("Provide hard-negative points GeoJSON?", default=False):
        hard_neg_path = prompt_path("Hard-negative GeoJSON path",
                                    must_exist=True, extensions=[".geojson", ".json"])

    chip_cfg = ChipConfig(chip_size=chip_size, rand_offset_max=rand_offset,
                          nodata_max_fraction=nodata_frac)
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

    return TrainConfig(**train_kwargs)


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
#  Full Pipeline  (10 stages)
# ═════════════════════════════════════════════════════════════════════════════

def run_full_pipeline():
    T = 10

    # ── 1  Project Configuration ─────────────────────────────────────────────
    print_header(1, T, "Project Configuration")
    name, output_dir = _ask_project_config()
    proj_cfg = _build_proj_config(name, output_dir)
    print_success(f"Project: [magenta]{proj_cfg.project_dir}[/magenta]")

    # ── 2  Directory Creation ────────────────────────────────────────────────
    print_header(2, T, "Directory Setup")
    _create_project_dirs(proj_cfg, full=True)

    # Master seed — propagated to all random operations for reproducibility
    print_info(f"Please suggest a random seed to ensure consistency across runs.")
    master_seed = prompt_int("Master random seed (used for all random operations)",
                             default=42, min_val=0)
    print_info(f"Seed [yellow]{master_seed}[/yellow] will be used across all stages.")

    # ── 3  Data Import ───────────────────────────────────────────────────────
    print_header(3, T, "Data Import")
    images_dir, labels_path, classes_path = _ask_data_import()

    def _load_data():
        imgs = read_all_images(images_dir)
        lbls = read_geojson(labels_path)
        cls = parse_classes_file(classes_path)
        lbls = reproject_to_crs(lbls, imgs[0].crs_epsg)
        return imgs, lbls, cls

    images_src, labels_gdf, classes = _run_stage("Data Import", _load_data)
    print_success(f"Loaded {len(images_src)} images, {len(labels_gdf)} labels, {len(classes)} classes")
    for c in classes:
        print_step(f"Class {c.class_id}: {c.class_name}")

    # ── 4  Chip Generation ───────────────────────────────────────────────────
    print_header(4, T, "Chip Generation")
    chip_cfg, neg_cfg = _ask_chip_config()
    chip_cfg.random_seed = master_seed

    proceed = confirm_and_proceed("Chip Generation", {
        "Chip size": f"{chip_cfg.chip_size}px",
        "Random offset max": f"{chip_cfg.rand_offset_max}px",
        "Max nodata fraction": str(chip_cfg.nodata_max_fraction),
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

    # ── 5  Data Split ────────────────────────────────────────────────────────
    print_header(5, T, "Data Split")
    split_cfg = _ask_split_config()
    split_cfg.random_seed = master_seed

    split_chips = _run_stage("Data Split", split_dataset, all_chips, split_cfg)
    counts = Counter(c.data_split for c in split_chips)
    print_success(
        f"Split: train={counts.get('train', 0)}, "
        f"val={counts.get('val', 0)}, test={counts.get('test', 0)}"
    )

    # ── 5.5  Sanity Check (NEW) ──────────────────────────────────────────────
    print_header(5.5, T, "Sanity Check: Label Visualization")
    print_step("Generating sample visualizations for manual verification...")
    
    sanity_output, num_sampled = visualize_sample_chips(
        chips_dir=proj_cfg.prepared_dir,
        sample_size=10,
        output_dir=proj_cfg.project_dir / "sanity_check"
    )
    
    print_success(
        f"✅ Sanity check complete! {num_sampled} sample chips visualized.\n"
        f"📁 Check: {sanity_output}\n"
        f"💡 Review the labeled images to verify chip generation is correct."
    )

    # ── 6  Class Balancing ───────────────────────────────────────────────────
    print_header(6, T, "Class Balancing")
    bal_cfg = _ask_balance_config()

    balanced_chips = _run_stage("Class Balancing", balance_chips_pipeline,
                                split_chips, bal_cfg, classes, master_seed)
    bal_counts = Counter(c.data_split for c in balanced_chips)
    print_success(
        f"After balancing: train={bal_counts.get('train', 0)}, "
        f"val={bal_counts.get('val', 0)}, test={bal_counts.get('test', 0)}"
    )

    # ── 7  Augmentation & Data Formatting ────────────────────────────────────
    print_header(7, T, "Augmentation & Data Formatting")
    aug_cfg = _ask_augment_config()
    aug_cfg.random_seed = master_seed

    # We need model_type for formatting; ask now so stage 8 prompt is lighter.
    model_idx = prompt_choice("Target model format", model_types, default=0)
    model_type = model_types[model_idx]

    def _prepare_and_augment():
        print_step(f"Formatting data for {model_type}...")
        prep_dir = create_prepared_dirs(proj_cfg.prepared_dir)
        config_path = _format_for_model(model_type, balanced_chips, prep_dir, classes)

        for split in ("train", "val", "test"):
            n_img = len(list((prep_dir / split / "images").glob("*.png")))
            n_lbl = len(list((prep_dir / split / "labels").glob("*.txt")))
            print_step(f"{split}: {n_img} images, {n_lbl} labels")

        print_step("Augmenting training data...")
        aug_count = augment_training_data(prep_dir, aug_cfg)
        n_train = len(list((prep_dir / "train" / "images").glob("*.png")))
        print_info(f"Created {aug_count} augmented chips ({n_train} total train images)")

        # Faster R-CNN: convert the (now augmented) YOLO dataset to COCO annotations.
        if model_type == "frcnn":
            print_step("Converting labels to COCO format...")
            yolo_to_coco(prep_dir, classes)

        return config_path

    data_yaml = _run_stage("Augmentation & Formatting", _prepare_and_augment)
    print_success(f"Model config: {data_yaml}")

    # ── 8  Training ──────────────────────────────────────────────────────────
    print_header(8, T, "Training")
    train_cfg = _ask_train_config()
    train_cfg.random_seed = master_seed
    # Override model_type to match formatting choice
    if train_cfg.model_type == model_type:
        print_info("Override model_type to match formatting model choice (stage 7)")
        train_cfg.model_type = model_type

    proceed = confirm_and_proceed("Training Configuration", {
        "Model": f"{train_cfg.model_type} / {variant_of(train_cfg)}",
        "Pretrained": str(train_cfg.pretrained),
        "Epochs": str(train_cfg.epochs),
        "Batch size": str(train_cfg.batch_size),
        "Learning rate": str(train_cfg.learning_rate),
        "Optimizer": train_cfg.optimizer,
        "Patience": str(train_cfg.patience),
        "IoU threshold": str(train_cfg.iou_threshold),
    })
    if not proceed:
        train_cfg = _ask_train_config()
        train_cfg.random_seed = master_seed
        train_cfg.model_type = model_type

    device = get_device()
    print_info(f"Device: [magenta]{device}[/magenta]")

    t0 = time.time()
    best_weights = _run_stage("Training", train, data_yaml, train_cfg, proj_cfg, device)
    print_success(f"Training complete in {_fmt_time(time.time() - t0)}")
    print_success(f"Best weights: {best_weights}")

    # ── 9  Prediction / Inference ────────────────────────────────────────────
    print_header(9, T, "Prediction / Inference")
    inf_cfg, weights_path, inf_images_dir = _ask_inference_config(
        weights_default=proj_cfg.weights_dir / "best.pt",
    )

    inf_images = _run_stage("Load inference images", read_all_images, inf_images_dir)
    print_info(f"Running inference on {len(inf_images)} image(s)")

    t0 = time.time()
    results = _run_stage("Inference", _run_inference_loop,
                         inf_images, weights_path, inf_cfg, device, model_type)
    total_dets = sum(len(preds) for _, preds in results)
    print_success(f"Inference complete: {total_dets} detections ({_fmt_time(time.time() - t0)})")

    # ── 10  Export & Visualization ───────────────────────────────────────────
    print_header(10, T, "Export & Visualization")
    export_cfg = _ask_export_config()

    _run_stage("Export", _run_export, results, export_cfg, proj_cfg.pred_dir)
    print_success("All exports complete.")
    print_completion_banner(proj_cfg.pred_dir)


# ═════════════════════════════════════════════════════════════════════════════
#  Inference-Only Pipeline  (4 stages)
# ═════════════════════════════════════════════════════════════════════════════

def run_inference_pipeline():
    T = 4

    # ── 1  Project Configuration ─────────────────────────────────────────────
    print_header(1, T, "Project Configuration")
    name, output_dir = _ask_project_config()
    proj_cfg = _build_proj_config(name, output_dir)
    print_success(f"Project: [magenta]{proj_cfg.project_dir}[/magenta]")

    # Create only the predictions directory
    _create_project_dirs(proj_cfg, full=False)

    # ── 2  Inference Setup ───────────────────────────────────────────────────
    print_header(2, T, "Inference Setup")
    print_info("Provide paths and model info for inference-only mode.")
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

    # ── 3  Prediction / Inference ────────────────────────────────────────────
    print_header(3, T, "Prediction / Inference")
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

    # ── 4  Export & Visualization ────────────────────────────────────────────
    print_header(4, T, "Export & Visualization")
    export_cfg = _ask_export_config()

    _run_stage("Export", _run_export, results, export_cfg, proj_cfg.pred_dir)
    print_success("All exports complete.")
    print_completion_banner(proj_cfg.pred_dir)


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

        if mode == "full":
            run_full_pipeline()
        else:
            run_inference_pipeline()

    except KeyboardInterrupt:
        console.print("\n\n  [yellow]⚠ Pipeline interrupted. Thank you for using ODEON.[/yellow]\n")
        print_info("Remember: ODEON cannot replace human analysts.")
        sys.exit(1)


if __name__ == "__main__":
    main()
