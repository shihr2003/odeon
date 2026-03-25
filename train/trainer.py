"""
Training pipelines
Author: Casey Shi
Date: Mar 23, 2026
"""

import csv
import json
import random
import shutil
import numpy as np
import torch
from pathlib import Path
from datetime import datetime

from config import TrainConfig, ProjConfig
from utils.device import get_device
from models.yolo import load_yolo_model
from models.rtdetr import load_rtdetr_model


# Logging

YOLO_METRIC_KEYS = [
    "train/box_loss", "train/cls_loss", "train/dfl_loss",
    "val/box_loss", "val/cls_loss", "val/dfl_loss",
    "metrics/precision(B)", "metrics/recall(B)",
    "metrics/mAP50(B)", "metrics/mAP50-95(B)",
]


def log_epoch_metrics(metrics: dict, epoch: int, log_path: Path) -> None:
    """Appends one row to training_log.csv with epoch metrics. Run this at each epoch end."""
    fieldnames = ["epoch"] + YOLO_METRIC_KEYS
    write_header = not log_path.exists()

    with open(log_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()

        row = {"epoch": epoch}
        for key in YOLO_METRIC_KEYS:
            row[key] = metrics.get(key, "")
        writer.writerow(row)


def save_training_summary(results, train_cfg: TrainConfig, proj_cfg: ProjConfig) -> Path:
    """Saves a summary JSON after training completes. Returns path to the JSON."""
    results_dict = results.results_dict if hasattr(results, "results_dict") else {}
    save_dir = Path(results.save_dir) if hasattr(results, "save_dir") else None

    summary = {
        "project": proj_cfg.project_name,
        "model_type": train_cfg.model_type,
        "variant": train_cfg.rtdetr_variant if train_cfg.model_type == "rtdetr" else train_cfg.yolo_variant,
        "epochs": train_cfg.epochs,
        "batch_size": train_cfg.batch_size,
        "learning_rate": train_cfg.learning_rate,
        "optimizer": train_cfg.optimizer,
        "best_mAP50": results_dict.get("metrics/mAP50(B)", None),
        "best_mAP50-95": results_dict.get("metrics/mAP50-95(B)", None),
        "best_precision": results_dict.get("metrics/precision(B)", None),
        "best_recall": results_dict.get("metrics/recall(B)", None),
        "save_dir": str(save_dir) if save_dir else None,
        "timestamp": datetime.now().isoformat(),
    }

    proj_cfg.logs_dir.mkdir(parents=True, exist_ok=True)
    summary_path = proj_cfg.logs_dir / "training_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    return summary_path


# YOLO training

def train_yolo(data_yaml: Path,
               train_cfg: TrainConfig,
               proj_cfg: ProjConfig,
               device: torch.device
               ) -> Path:
    """
    Trains a YOLO model using the Ultralytics API.
    Returns the path to best.pt.
    """
    # Seed all RNG sources for reproducibility
    random.seed(train_cfg.random_seed)
    np.random.seed(train_cfg.random_seed)
    torch.manual_seed(train_cfg.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_cfg.random_seed)

    pretrained_setting = train_cfg.pretrained
    model = load_yolo_model(train_cfg.yolo_variant, pretrained_setting)

    # Register per-epoch CSV logging callback
    log_path = proj_cfg.logs_dir / "training_log.csv"
    proj_cfg.logs_dir.mkdir(parents=True, exist_ok=True)

    def on_epoch_end(trainer):
        log_epoch_metrics(trainer.metrics, trainer.epoch, log_path)

    model.add_callback("on_train_epoch_end", on_epoch_end)

    # Map TrainConfig fields to Ultralytics arguments
    results = model.train(
        data=str(data_yaml),
        epochs=train_cfg.epochs,
        batch=train_cfg.batch_size,
        imgsz=train_cfg.yolo_img_size,
        device=str(device),
        project=str(proj_cfg.weights_dir),
        name=proj_cfg.project_name,
        patience=train_cfg.patience,
        lr0=train_cfg.learning_rate,
        optimizer=train_cfg.optimizer,
        weight_decay=train_cfg.weight_decay,
        dropout=train_cfg.dropout,
        iou=train_cfg.iou_threshold,
        workers=train_cfg.num_workers,
        seed=train_cfg.random_seed,
        deterministic=True,             # CUDA determinism (may reduce performance)
        exist_ok=True,
        verbose=True,
    )

    # Copy best weights to project weights directory
    proj_cfg.weights_dir.mkdir(parents=True, exist_ok=True)
    best_src = Path(results.save_dir) / "weights" / "best.pt"
    best_dst = proj_cfg.weights_dir / "best.pt"
    if best_src.exists():
        shutil.copy2(best_src, best_dst)

    save_training_summary(results, train_cfg, proj_cfg)
    print(f"Training complete. Best weights: {best_dst}")
    return best_dst


# RT-DETR training

def train_rtdetr(data_yaml: Path,
                 train_cfg: TrainConfig,
                 proj_cfg: ProjConfig,
                 device: torch.device
                 ) -> Path:
    """
    Trains an RT-DETR model using the Ultralytics API.
    Returns the path to best.pt.
    """
    # Seed all RNG sources for reproducibility
    random.seed(train_cfg.random_seed)
    np.random.seed(train_cfg.random_seed)
    torch.manual_seed(train_cfg.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_cfg.random_seed)

    pretrained_setting = train_cfg.pretrained
    model = load_rtdetr_model(train_cfg.rtdetr_variant, pretrained_setting)

    # Register per-epoch CSV logging callback
    log_path = proj_cfg.logs_dir / "training_log.csv"
    proj_cfg.logs_dir.mkdir(parents=True, exist_ok=True)

    def on_epoch_end(trainer):
        log_epoch_metrics(trainer.metrics, trainer.epoch, log_path)

    model.add_callback("on_train_epoch_end", on_epoch_end)

    # Map TrainConfig fields to Ultralytics arguments
    results = model.train(
        data=str(data_yaml),
        epochs=train_cfg.epochs,
        batch=train_cfg.batch_size,
        imgsz=train_cfg.rtdetr_img_size,
        device=str(device),
        project=str(proj_cfg.weights_dir),
        name=proj_cfg.project_name,
        patience=train_cfg.patience,
        lr0=train_cfg.learning_rate,
        optimizer=train_cfg.optimizer,
        weight_decay=train_cfg.weight_decay,
        workers=train_cfg.num_workers,
        seed=train_cfg.random_seed,
        deterministic=True,
        exist_ok=True,
        verbose=True,
    )

    # Copy best weights to project weights directory
    proj_cfg.weights_dir.mkdir(parents=True, exist_ok=True)
    best_src = Path(results.save_dir) / "weights" / "best.pt"
    best_dst = proj_cfg.weights_dir / "best.pt"
    if best_src.exists():
        shutil.copy2(best_src, best_dst)

    save_training_summary(results, train_cfg, proj_cfg)
    print(f"Training complete. Best weights: {best_dst}")
    return best_dst


# Top-level train() function

def train(data_yaml: Path,
          train_cfg: TrainConfig,
          proj_cfg: ProjConfig,
          device: torch.device = None
          ) -> Path:
    """
    Top-level training entry point. Routes to model-specific trainer
    based on train_cfg.model_type. Returns path to best weights.
    """
    if device is None:
        device = get_device()

    if train_cfg.model_type == "yolo":
        return train_yolo(data_yaml, train_cfg, proj_cfg, device)
    elif train_cfg.model_type == "rtdetr":
        return train_rtdetr(data_yaml, train_cfg, proj_cfg, device)
    else:
        raise ValueError(
            f"Unsupported model type: '{train_cfg.model_type}'. "
            f"Currently supported: 'yolo', 'rtdetr'"
        )


# python train/trainer.py — full pipeline test
if __name__ == "__main__":
    from collections import Counter, defaultdict

    from config import *
    from data_io.raster import read_all_images
    from data_io.vector import parse_classes_file, read_geojson
    from tiling.positive import extract_positive_chips
    from tiling.negative import extract_neg_centers
    from data.prepare import (
        create_prepared_dirs, split_dataset, format_yolo, write_data_yaml, _class_key,
    )
    from data.augment import augment_training_data
    from models.yolo import get_available_variants

    # ── Paths & configs ──────────────────────────────────────────────
    dev_dir = Path("/Users/yesac/Schmidt/ODEON/dev_testing")
    label_path      = dev_dir / "labels_03191600.geojson"
    classes_file     = Path("/Users/yesac/Schmidt/Outputs/20260316_2CORONA/training_data/classes.txt")
    images_src_dir   = Path("/Users/yesac/Schmidt/20260319_test_CORONA/input/")

    pos_out_dir      = dev_dir / "pos_trainer_test_0323_2"
    neg_out_dir      = dev_dir / "neg_trainer_test_0323_2"
    prepared_dir     = dev_dir / "prepared_trainer_test_0323_2"
    weights_dir      = dev_dir / "weights_trainer_test_0323_2"
    logs_dir         = dev_dir / "logs_trainer_test_0323_2"

    chip_cfg = ChipConfig(chip_size=512, rand_offset_max=128, nodata_max_fraction=0.25)
    neg_cfg  = NegSamplingConfig(neg_count=100, min_distance_px=1000)
    split_cfg = SplitConfig(train_ratio=0.7, val_ratio=0.2, stratify_by_class=True, random_seed=42)
    aug_cfg  = AugmentationConfig(n_augmentations=2)
    train_cfg = TrainConfig(
        model_type="yolo",
        epochs=3,
        batch_size=4,
        learning_rate=0.001,
        optimizer="AdamW",
        patience=3,
        yolo_variant="yolo11n",
        yolo_img_size=512,
    )
    proj_cfg = ProjConfig(
        project_name="trainer_test_0323",
        output_dir=dev_dir,
        project_dir=dev_dir,
        input_dir=images_src_dir,
        training_dir=dev_dir / "training_data",
        chips_dir=dev_dir / "tiles",
        pos_chips_dir=pos_out_dir,
        neg_chips_dir=neg_out_dir,
        prepared_dir=prepared_dir,
        weights_dir=weights_dir,
        logs_dir=logs_dir,
        pred_dir=dev_dir / "predictions",
    )

    # ── Load source data ─────────────────────────────────────────────
    images_src = read_all_images(images_src_dir)
    labels_gdf = read_geojson(label_path)
    classes    = parse_classes_file(classes_file)
    print(f"Loaded {len(images_src)} images, {len(labels_gdf)} labels, {len(classes)} classes")

    # ── Step 1: Generate positive chips ──────────────────────────────
    print("\n--- Step 1: positive chips ---")
    pos_chips = extract_positive_chips(
        labels_gdf=labels_gdf,
        images_src=images_src,
        chip_cfg=chip_cfg,
        pos_output_dir=pos_out_dir,
        model_type="yolo",
    )
    print(f"Created {len(pos_chips)} positive chips (3-band RGB)")

    # ── Step 2: Generate negative chips ──────────────────────────────
    print("\n--- Step 2: negative chips ---")
    pos_centers = [(c.center_geo[0], c.center_geo[1]) for c in pos_chips]
    neg_chips = extract_neg_centers(
        neg_cfg=neg_cfg,
        images_src=images_src,
        chip_cfg=chip_cfg,
        neg_output_dir=neg_out_dir,
        pos_centers=pos_centers,
    )
    print(f"Created {len(neg_chips)} negative chips")

    all_chips: list = pos_chips + neg_chips
    print(f"Total chips: {len(all_chips)}")

    # ── Step 3: Split dataset ────────────────────────────────────────
    print("\n--- Step 3: split dataset ---")
    split_chips = split_dataset(all_chips, split_cfg)
    split_counts = Counter(c.data_split for c in split_chips)
    print(f"Split: {dict(split_counts)}")

    # ── Step 4: Format for YOLO & write data.yaml ────────────────────
    print("\n--- Step 4: format_yolo + write_data_yaml ---")
    prep_dir = create_prepared_dirs(prepared_dir)
    format_yolo(split_chips, prep_dir)
    data_yaml = write_data_yaml(
        prepared_out_dir=prep_dir,
        classes=classes,
        train_path=prep_dir / "train" / "images",
        val_path=prep_dir / "val" / "images",
        test_path=prep_dir / "test" / "images",
    )
    for split in ("train", "val", "test"):
        n_img = len(list((prep_dir / split / "images").glob("*.png")))
        n_lbl = len(list((prep_dir / split / "labels").glob("*.txt")))
        print(f"  {split}: {n_img} images, {n_lbl} labels")
    print(f"data.yaml: {data_yaml}")

    # ── Step 5: Augment training split ───────────────────────────────
    print("\n--- Step 5: augment training data ---")
    aug_count = augment_training_data(prep_dir, aug_cfg)
    n_after = len(list((prep_dir / "train" / "images").glob("*.png")))
    print(f"Created {aug_count} augmented chips ({n_after} total train images)")

    # ── Step 6: Train YOLO ───────────────────────────────────────────
    print("\n--- Step 6: train_yolo (3 epochs) ---")
    device_test = get_device()
    print(f"Device: {device_test}")
    best_pt = train(data_yaml, train_cfg, proj_cfg, device_test)

    # ── Step 7: Verify outputs ───────────────────────────────────────
    print("\n--- Step 7: verify outputs ---")
    log_csv      = logs_dir / "training_log.csv"
    summary_json = logs_dir / "training_summary.json"

    print(f"training_log.csv exists: {log_csv.exists()}")
    if log_csv.exists():
        lines = log_csv.read_text().strip().splitlines()
        print(f"  Header: {lines[0]}")
        print(f"  Rows logged: {len(lines) - 1}")
        print(f"  Last row: {lines[-1]}")

    print(f"training_summary.json exists: {summary_json.exists()}")
    if summary_json.exists():
        summary = json.loads(summary_json.read_text())
        for k, v in summary.items():
            print(f"  {k}: {v}")

    print(f"best.pt exists: {best_pt.exists()}")
    print("\nFull pipeline test complete.")