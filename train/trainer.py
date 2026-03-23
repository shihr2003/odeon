"""
Training pipelines
Author: Casey Shi
Date: Mar 23, 2026
"""

import csv
import json
import shutil
import torch
from pathlib import Path
from datetime import datetime

from config import TrainConfig, ProjConfig
from utils.device import get_device
from models.yolo import load_yolo_model


# Logging

YOLO_METRIC_KEYS = [
    "train/box_loss", "train/cls_loss", "train/dfl_loss",
    "val/box_loss", "val/cls_loss", "val/dfl_loss",
    "metrics/precision(B)", "metrics/recall(B)",
    "metrics/mAP50(B)", "metrics/mAP50-95(B)",
]


def log_epoch_metrics(metrics: dict, epoch: int, log_path: Path) -> None:
    """Appends one row to training_log.csv with epoch metrics."""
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
        "variant": train_cfg.yolo_variant,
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
    model = load_yolo_model(train_cfg.yolo_variant, pretrained=True)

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
    else:
        raise ValueError(
            f"Unsupported model type: '{train_cfg.model_type}'. "
            f"Currently supported: 'yolo'"
        )


# python train/trainer.py testing
if __name__ == "__main__":

    from models.yolo import get_available_variants

    # --- Test paths ---
    dev_dir = Path("/Users/yesac/Schmidt/ODEON/dev_testing")
    prepared_dir_test = dev_dir / "prepared_test"
    data_yaml_test = prepared_dir_test / "data.yaml"
    weights_dir_test = dev_dir / "weights_test"
    logs_dir_test = dev_dir / "logs_test"

    # --- Test 1: get_available_variants ---
    print("--- Test 1: get_available_variants ---")
    variants = get_available_variants()
    print(f"Available YOLO variants: {variants}")

    # --- Test 2: load_yolo_model ---
    print("\n--- Test 2: load_yolo_model ---")
    model_test = load_yolo_model("yolo11m", pretrained=True)
    print(f"Loaded model: {model_test.model.__class__.__name__}")
    print(f"Model task: {model_test.task}")

    # --- Test 3: train_yolo (short run) ---
    print("\n--- Test 3: train_yolo (3 epochs) ---")
    train_cfg_test = TrainConfig(
        model_type="yolo",
        epochs=3,
        batch_size=4,
        learning_rate=0.001,
        optimizer="AdamW",
        patience=3,
        yolo_variant="yolo11n",       # smallest variant for quick test
        yolo_img_size=512,
    )
    proj_cfg_test = ProjConfig(
        project_name="trainer_test",
        output_dir=dev_dir,
        project_dir=dev_dir,
        input_dir=dev_dir / "input",
        training_dir=dev_dir / "training_data",
        chips_dir=dev_dir / "tiles",
        pos_chips_dir=dev_dir / "pos",
        neg_chips_dir=dev_dir / "neg",
        prepared_dir=prepared_dir_test,
        weights_dir=weights_dir_test,
        logs_dir=logs_dir_test,
        pred_dir=dev_dir / "predictions",
    )

    device_test = get_device()
    print(f"Device: {device_test}")
    print(f"data.yaml: {data_yaml_test}")
    print(f"data.yaml exists: {data_yaml_test.exists()}")

    best_pt = train_yolo(data_yaml_test, train_cfg_test, proj_cfg_test, device_test)

    # --- Test 4: verify outputs ---
    print("\n--- Test 4: verify outputs ---")
    log_csv = logs_dir_test / "training_log.csv"
    summary_json = logs_dir_test / "training_summary.json"

    print(f"training_log.csv exists: {log_csv.exists()}")
    if log_csv.exists():
        lines = log_csv.read_text().strip().splitlines()
        print(f"  Header: {lines[0]}")
        print(f"  Rows: {len(lines) - 1}")
        print(f"  Last row: {lines[-1]}")

    print(f"training_summary.json exists: {summary_json.exists()}")
    if summary_json.exists():
        summary = json.loads(summary_json.read_text())
        for k, v in summary.items():
            print(f"  {k}: {v}")

    print(f"best.pt exists: {best_pt.exists()}")