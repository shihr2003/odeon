"""
Multi-attribute (MA) classifier training.
Mirrors the torchvision-detector trainer structure: seeded, per-epoch CSV
logging, early stopping, best-weights bundle, post-training curve plot.
Loss is masked BCE so partially annotated attribute data still trains.

Author: Casey H. Shi
Date: July 24, 2026
"""

import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import MATrainConfig, ProjConfig
from utils.device import is_gpu_device
from models.ma_classifier import load_ma_model
from data.attributes import FeatureCropDataset
from data.manifest import load_manifest
from train.trainer import _build_optimizer, log_epoch_metrics, warm_start_from_checkpoint
from train.torch_metrics import plot_training_curves

# Metric columns logged by the MA trainer.
MA_METRIC_KEYS = [
    "train/loss", "val/loss",
    "val/macro_f1", "val/precision", "val/recall",
]

MA_WEIGHTS_NAME = "ma_best.pt"


def _masked_bce(logits, targets, masks) -> torch.Tensor:
    """BCE-with-logits averaged over labeled cells only."""
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, targets, reduction="none")
    return (loss * masks).sum() / masks.sum().clamp(min=1.0)


@torch.no_grad()
def _evaluate_ma(model, loader, device, threshold: float = 0.5) -> dict:
    """
    Validation loss + multi-label metrics at a fixed threshold, counting only
    labeled cells. Macro-F1 averages per-attribute F1 (attributes with no
    labeled positives and no predicted positives count as F1 = 0 unless empty).
    """
    model.eval()
    total_loss, n_batches = 0.0, 0
    tp = fp = fn = None

    for crops, targets, masks in loader:
        crops = crops.to(device)
        targets = targets.to(device)
        masks = masks.to(device)
        logits = model(crops)
        total_loss += float(_masked_bce(logits, targets, masks).item())
        n_batches += 1

        preds = (torch.sigmoid(logits) >= threshold).float()
        if tp is None:
            n_attr = targets.shape[1]
            tp = torch.zeros(n_attr)
            fp = torch.zeros(n_attr)
            fn = torch.zeros(n_attr)
        tp += ((preds == 1) & (targets == 1) & (masks == 1)).sum(dim=0).cpu()
        fp += ((preds == 1) & (targets == 0) & (masks == 1)).sum(dim=0).cpu()
        fn += ((preds == 0) & (targets == 1) & (masks == 1)).sum(dim=0).cpu()

    if tp is None:
        return {"val/loss": float("nan"), "val/macro_f1": 0.0,
                "val/precision": 0.0, "val/recall": 0.0, "per_attribute_f1": []}

    per_f1 = (2 * tp / (2 * tp + fp + fn).clamp(min=1e-9)).tolist()
    micro_p = float(tp.sum() / (tp.sum() + fp.sum())) if float(tp.sum() + fp.sum()) else 0.0
    micro_r = float(tp.sum() / (tp.sum() + fn.sum())) if float(tp.sum() + fn.sum()) else 0.0

    return {
        "val/loss": total_loss / max(n_batches, 1),
        "val/macro_f1": float(np.mean(per_f1)) if per_f1 else 0.0,
        "val/precision": micro_p,
        "val/recall": micro_r,
        "per_attribute_f1": per_f1,
    }


def train_ma_classifier(prepared_dir: Path,
                        ma_cfg: MATrainConfig,
                        proj_cfg: ProjConfig,
                        device: torch.device
                        ) -> Path:
    """
    Trains the multi-attribute classifier on feature crops from a prepared
    directory (its manifest must have attributes). Returns path to ma_best.pt
    (a bundle: state_dict + metadata for inference).
    """
    prepared_dir = Path(prepared_dir)
    manifest = load_manifest(prepared_dir)
    attribute_names = list(manifest["attributes"])
    if not attribute_names:
        raise ValueError(
            "This prepared dataset has no attributes. Provide attribute columns "
            "in the labels GeoJSON, or fill and import the annotation template "
            "(ma_annotations.csv) first."
        )

    # Seed all RNG sources for reproducibility
    random.seed(ma_cfg.random_seed)
    np.random.seed(ma_cfg.random_seed)
    torch.manual_seed(ma_cfg.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(ma_cfg.random_seed)

    train_ds = FeatureCropDataset(prepared_dir, manifest, "train", ma_cfg, training=True)
    val_ds = FeatureCropDataset(prepared_dir, manifest, "val", ma_cfg, training=False)
    if len(train_ds) == 0:
        raise ValueError(
            "No labeled feature crops in the train split — every feature's "
            "attributes are blank. Fill in the annotation CSV and re-import it."
        )
    print(f"  MA crops: {len(train_ds)} train, {len(val_ds)} val "
          f"({len(attribute_names)} attributes: {', '.join(attribute_names)})")

    pin = is_gpu_device(device)
    # drop_last (when affordable) protects BatchNorm backbones from a trailing batch of 1
    train_loader = DataLoader(train_ds, batch_size=ma_cfg.batch_size, shuffle=True,
                              num_workers=ma_cfg.num_workers, pin_memory=pin,
                              drop_last=len(train_ds) > ma_cfg.batch_size)
    val_loader = None
    if len(val_ds) > 0:
        val_loader = DataLoader(val_ds, batch_size=ma_cfg.batch_size, shuffle=False,
                                num_workers=ma_cfg.num_workers, pin_memory=pin)

    model = load_ma_model(ma_cfg.backbone, len(attribute_names), ma_cfg.pretrained)
    if ma_cfg.resume_checkpoint:
        warm_start_from_checkpoint(model, ma_cfg.resume_checkpoint)
    model.to(device)
    optimizer = _build_optimizer([p for p in model.parameters() if p.requires_grad], ma_cfg)

    proj_cfg.logs_dir.mkdir(parents=True, exist_ok=True)
    proj_cfg.weights_dir.mkdir(parents=True, exist_ok=True)
    log_path = proj_cfg.logs_dir / "ma_training_log.csv"
    best_dst = proj_cfg.weights_dir / MA_WEIGHTS_NAME

    def _save_bundle():
        torch.save({
            "model_type": "ma_classifier",
            "backbone": ma_cfg.backbone,
            "attribute_names": attribute_names,
            "img_size": ma_cfg.img_size,
            "crop_margin": ma_cfg.crop_margin,
            "state_dict": model.state_dict(),
        }, best_dst)

    # Higher-is-better score: val macro-F1 if we have a val set, else -train loss.
    best_score = float("-inf")
    best_per_attr: list = []
    epochs_no_improve = 0

    for epoch in range(ma_cfg.epochs):
        model.train()
        running, n_batches = 0.0, 0
        for crops, targets, masks in train_loader:
            crops = crops.to(device)
            targets = targets.to(device)
            masks = masks.to(device)

            loss = _masked_bce(model(crops), targets, masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running += float(loss.item())
            n_batches += 1

        train_loss = running / max(n_batches, 1)
        metrics = {"train/loss": train_loss}
        if val_loader is not None:
            val_metrics = _evaluate_ma(model, val_loader, device)
            per_attr = val_metrics.pop("per_attribute_f1")
            metrics.update(val_metrics)
            print(f"  Epoch {epoch + 1}/{ma_cfg.epochs}  "
                  f"train/loss={train_loss:.4f}  val/loss={metrics['val/loss']:.4f}  "
                  f"macro_f1={metrics['val/macro_f1']:.4f}  "
                  f"P={metrics['val/precision']:.4f}  R={metrics['val/recall']:.4f}")
        else:
            per_attr = []
            print(f"  Epoch {epoch + 1}/{ma_cfg.epochs}  train/loss={train_loss:.4f}")

        log_epoch_metrics(metrics, epoch, log_path, MA_METRIC_KEYS)

        score = metrics["val/macro_f1"] if val_loader is not None else -train_loss
        if score > best_score:
            best_score = score
            best_per_attr = per_attr
            epochs_no_improve = 0
            _save_bundle()
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= ma_cfg.patience:
                print(f"  early stopping at epoch {epoch + 1} (no improvement "
                      f"for {ma_cfg.patience} epochs)")
                break

    # Post-training diagnostics (don't let a plotting error abort training).
    try:
        plot_training_curves(log_path, proj_cfg.logs_dir / "ma_results.png", MA_METRIC_KEYS)
    except Exception as e:
        print(f"  [warn] diagnostics failed: {e}")

    summary = {
        "project": proj_cfg.project_name,
        "model_type": "ma_classifier",
        "backbone": ma_cfg.backbone,
        "attributes": attribute_names,
        "epochs": ma_cfg.epochs,
        "batch_size": ma_cfg.batch_size,
        "learning_rate": ma_cfg.learning_rate,
        "optimizer": ma_cfg.optimizer,
        "resume_checkpoint": ma_cfg.resume_checkpoint or None,
        "crop_margin": ma_cfg.crop_margin,
        "use_augmented_chips": ma_cfg.use_augmented_chips,
        "n_train_crops": len(train_ds),
        "n_val_crops": len(val_ds),
        "best_val_macro_f1": best_score if val_loader is not None else None,
        "best_per_attribute_f1": dict(zip(attribute_names, best_per_attr)),
        "timestamp": datetime.now().isoformat(),
    }
    with open(proj_cfg.logs_dir / "ma_training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"MA training complete. Best weights: {best_dst}"
          + (f"  (best val macro-F1={best_score:.4f})" if val_loader is not None else ""))
    return best_dst
