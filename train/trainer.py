"""
Training pipelines
Author: Casey Shi
Date: Mar 23, 2026
Updated: Jun 9, 2026 (adding F-R-CNN support)
"""

import csv
import json
import random
import shutil
import numpy as np
import torch
from pathlib import Path
from datetime import datetime

from torch.utils.data import DataLoader

from config import TrainConfig, ProjConfig
from utils.device import get_device, is_gpu_device
from models.yolo import load_yolo_model
from models.rtdetr import load_rtdetr_model
from models.frcnn import load_frcnn_model
from models.ssd import load_ssd_model
from data.coco import yolo_to_coco, CocoDetection, detection_collate_fn
from train.torch_metrics import (
    save_sample_batch, plot_training_curves, plot_confusion_matrix,
)


# Logging

YOLO_METRIC_KEYS = [
    "train/box_loss", "train/cls_loss", "train/dfl_loss",
    "val/box_loss", "val/cls_loss", "val/dfl_loss",
    "metrics/precision(B)", "metrics/recall(B)",
    "metrics/mAP50(B)", "metrics/mAP50-95(B)",
]

# Metric columns logged by the torchvision detectors (Faster R-CNN / SSD).
TORCH_DETECTION_METRIC_KEYS = [
    "train/loss", "val/loss",
    "val/mAP50", "val/mAP50-95", "val/precision", "val/recall",
]


def variant_of(train_cfg: TrainConfig) -> str:
    """Return the variant string for the current model_type."""
    return {
        "yolo": train_cfg.yolo_variant,
        "rtdetr": train_cfg.rtdetr_variant,
        "frcnn": train_cfg.frcnn_variant,
        "ssd": train_cfg.ssd_variant,
    }.get(train_cfg.model_type, train_cfg.yolo_variant)


def log_epoch_metrics(metrics: dict, epoch: int, log_path: Path,
                      metric_keys: list = None) -> None:
    """Appends one row to training_log.csv with epoch metrics. Run this at each epoch end."""
    metric_keys = metric_keys if metric_keys is not None else YOLO_METRIC_KEYS
    fieldnames = ["epoch"] + metric_keys
    write_header = not log_path.exists()

    with open(log_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()

        row = {"epoch": epoch}
        for key in metric_keys:
            row[key] = metrics.get(key, "")
        writer.writerow(row)


def save_training_summary(results, train_cfg: TrainConfig, proj_cfg: ProjConfig,
                          extra: dict = None) -> Path:
    """
    Saves a summary JSON after training completes. Returns path to the JSON.
    `results` is the Ultralytics results object (yolo/rtdetr) or None (torch models);
    `extra` lets torch trainers add their own fields (e.g. best_val_loss).
    """
    results_dict = results.results_dict if hasattr(results, "results_dict") else {}
    save_dir = Path(results.save_dir) if hasattr(results, "save_dir") else None

    summary = {
        "project": proj_cfg.project_name,
        "model_type": train_cfg.model_type,
        "variant": variant_of(train_cfg),
        "epochs": train_cfg.epochs,
        "batch_size": train_cfg.batch_size,
        "learning_rate": train_cfg.learning_rate,
        "optimizer": train_cfg.optimizer,
        "resume_checkpoint": train_cfg.resume_checkpoint or None,
        "best_mAP50": results_dict.get("metrics/mAP50(B)", None),
        "best_mAP50-95": results_dict.get("metrics/mAP50-95(B)", None),
        "best_precision": results_dict.get("metrics/precision(B)", None),
        "best_recall": results_dict.get("metrics/recall(B)", None),
        "save_dir": str(save_dir) if save_dir else None,
        "timestamp": datetime.now().isoformat(),
    }
    if extra:
        summary.update(extra)

    proj_cfg.logs_dir.mkdir(parents=True, exist_ok=True)
    summary_path = proj_cfg.logs_dir / "training_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    return summary_path


# Warm-start from a previous checkpoint

def _checkpoint_state_dict(checkpoint) -> dict:
    """Pull a model state_dict out of an ODEON bundle or a raw checkpoint."""
    if not isinstance(checkpoint, dict):
        return {}
    for key in ("state_dict", "model_state", "model"):
        inner = checkpoint.get(key)
        if isinstance(inner, dict):
            return inner
    return checkpoint                       # assume it's already a bare state_dict


def warm_start_from_checkpoint(model, ckpt_path, map_location="cpu") -> tuple[int, int]:
    """
    Warm-start `model` from a previous checkpoint: copy over every tensor that
    matches by name AND shape, then return (loaded, total). Only the model
    weights are restored — the optimizer, epoch counter and LR schedule start
    fresh — so a failed/interrupted run can be continued from just its saved
    weights (best.pt / ma_best.pt), no training-state bundle required. Tensors
    that don't match (e.g. a differently sized head from another class count)
    are skipped rather than erroring.
    """
    ckpt_file = Path(ckpt_path).expanduser()
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_file}")
    try:                                    # prefer the safe (tensors-only) path
        checkpoint = torch.load(str(ckpt_file), map_location=map_location, weights_only=True)
    except Exception:                       # our bundles pickle metadata alongside tensors
        checkpoint = torch.load(str(ckpt_file), map_location=map_location, weights_only=False)

    state = _checkpoint_state_dict(checkpoint)
    target = model.state_dict()
    matched = {k: v for k, v in state.items()
               if k in target and hasattr(v, "shape") and target[k].shape == v.shape}
    model.load_state_dict(matched, strict=False)

    loaded, total = len(matched), len(target)
    print(f"  warm-start: loaded {loaded}/{total} tensors from {ckpt_file.name}")
    if loaded == 0:
        print("           [warn] no tensors matched — is this a checkpoint for the "
              "same model/variant?")
    elif loaded < total:
        print(f"           ({total - loaded} kept at init — e.g. a resized head or a "
              "partial/backbone-only checkpoint)")
    return loaded, total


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

    resume_ckpt = train_cfg.resume_checkpoint or None
    if resume_ckpt:
        print(f"  warm-start from checkpoint: {resume_ckpt}")
    model = load_yolo_model(train_cfg.yolo_variant, train_cfg.pretrained, checkpoint=resume_ckpt)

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
        deterministic=True,             # CUDA determinism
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

    resume_ckpt = train_cfg.resume_checkpoint or None
    if resume_ckpt:
        print(f"  warm-start from checkpoint: {resume_ckpt}")
    model = load_rtdetr_model(train_cfg.rtdetr_variant, train_cfg.pretrained, checkpoint=resume_ckpt)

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


# Torchvision detector training (Faster R-CNN / SSD)

def _build_optimizer(params, train_cfg: TrainConfig):
    """Build a torch optimizer from TrainConfig (AdamW / Adam / SGD)."""
    name = train_cfg.optimizer.lower()
    if name == "sgd":
        return torch.optim.SGD(params, lr=train_cfg.learning_rate, momentum=0.9,
                               weight_decay=train_cfg.weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=train_cfg.learning_rate,
                                weight_decay=train_cfg.weight_decay)
    return torch.optim.AdamW(params, lr=train_cfg.learning_rate,
                             weight_decay=train_cfg.weight_decay)


@torch.no_grad()
def _val_loss(model, loader, device) -> float:
    """
    Mean validation loss
    """
    if loader is None:
        return float("nan")
    model.train()
    total, n = 0.0, 0
    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(images, targets)
        total += float(sum(loss_dict.values()).item())
        n += 1
    return total / max(n, 1)


@torch.no_grad()
def _evaluate_coco(model, val_ds, coco_gt, device,
                   conf_threshold: float = 0.5, iou_threshold: float = 0.5) -> dict:
    """
    Evaluate the model on the validation set in a single inference pass.

    Returns {"val/mAP50", "val/mAP50-95", "val/precision", "val/recall"}.
    - mAP comes from pycocotools COCOeval (confidence-independent, IoU .50:.95 and .50).
    - precision/recall come from a fixed-threshold greedy match (conf >= conf_threshold,
      IoU >= iou_threshold), aggregated over all val images/classes — the same notion as
      the confusion matrix, and what's intuitive to read.
    """
    import contextlib
    import io
    from pycocotools.cocoeval import COCOeval
    from torchvision.ops import box_iou

    model.eval()
    detections = []
    tp = fp = fn = 0

    for i in range(len(val_ds)):
        image, target = val_ds[i]
        img_id = int(target["image_id"])
        out = model([image.to(device)])[0]

        boxes = out["boxes"].cpu()
        scores = out["scores"].cpu()
        labels = out["labels"].cpu()

        # COCO detections (all predictions, every score) for mAP
        for (x1, y1, x2, y2), s, lab in zip(boxes.tolist(), scores.tolist(), labels.tolist()):
            detections.append({
                "image_id": img_id,
                "category_id": int(lab),                 # labels already == category_id
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": float(s),
            })

        # Fixed-threshold precision/recall via greedy, class-aware IoU matching
        keep = scores >= conf_threshold
        p_boxes, p_labels = boxes[keep], labels[keep]
        g_boxes, g_labels = target["boxes"], target["labels"]
        ious = box_iou(p_boxes, g_boxes).numpy() if len(p_boxes) and len(g_boxes) else None

        matched = set()
        for pi in range(len(p_boxes)):                   # preds already sorted by score desc
            best_j, best_iou = -1, iou_threshold
            for gj in range(len(g_boxes)):
                if gj in matched or int(p_labels[pi]) != int(g_labels[gj]):
                    continue
                if ious is not None and ious[pi, gj] >= best_iou:
                    best_iou, best_j = ious[pi, gj], gj
            if best_j >= 0:
                matched.add(best_j)
                tp += 1
            else:
                fp += 1
        fn += len(g_boxes) - len(matched)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    map50 = map5095 = 0.0
    if detections:
        with contextlib.redirect_stdout(io.StringIO()):   # silence all pycocotools prints
            coco_dt = coco_gt.loadRes(detections)         # ("Loading...", "creating index...")
            evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
        map5095 = float(evaluator.stats[0])               # AP @[.50:.95]
        map50 = float(evaluator.stats[1])                 # AP @.50

    return {
        "val/mAP50": map50,
        "val/mAP50-95": map5095,
        "val/precision": precision,
        "val/recall": recall,
    }


def _train_progress(epoch: int, epochs: int, done: int, total: int, avg_loss: float) -> None:
    """Live per-batch training bar (carriage-return, no newline until epoch end)."""
    pct = done / total if total else 1.0
    filled = int(30 * pct)
    bar = "█" * filled + "░" * (30 - filled)
    print(f"\r  Epoch {epoch}/{epochs} |{bar}| {done}/{total} batches  "
          f"loss={avg_loss:.4f}", end="", flush=True)
    if done == total:
        print()


def _positive_first_indices(ds) -> list:
    """
    Order a CocoDetection's indices so chips that contain labels come first.
    Lets the diagnostic mosaics show real boxes instead of (alphabetically earlier)
    negatives. Uses the annotation index only — no images are loaded.
    """
    pos, neg = [], []
    for i, img in enumerate(ds.images):
        (pos if ds.anns_by_image.get(img["id"]) else neg).append(i)
    return pos + neg


def _load_torch_detector(train_cfg: TrainConfig, num_classes: int):
    """Construct the torchvision detector selected by train_cfg.model_type."""
    if train_cfg.model_type == "frcnn":
        return load_frcnn_model(
            train_cfg.frcnn_variant, num_classes, train_cfg.pretrained,
            backbone_weights=getattr(train_cfg, "frcnn_backbone_weights", "") or None)
    if train_cfg.model_type == "ssd":
        return load_ssd_model(train_cfg.ssd_variant, num_classes, train_cfg.pretrained)
    raise ValueError(f"Not a torchvision detector type: '{train_cfg.model_type}'")


def train_torch_detector(prepared_dir: Path,
                         train_cfg: TrainConfig,
                         proj_cfg: ProjConfig,
                         device: torch.device
                         ) -> Path:
    """
    Trains a torchvision detector (Faster R-CNN or SSD) on the COCO-formatted
    prepared directory. `prepared_dir` holds <split>/images and <split>/annotations.json.
    Returns the path to best.pt (a bundle: state_dict + metadata for inference).
    """
    prepared_dir = Path(prepared_dir)

    # Seed all RNG sources for reproducibility
    random.seed(train_cfg.random_seed)
    np.random.seed(train_cfg.random_seed)
    torch.manual_seed(train_cfg.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_cfg.random_seed)

    train_json = prepared_dir / "train" / "annotations.json"
    val_json = prepared_dir / "val" / "annotations.json"
    if not train_json.exists():
        raise FileNotFoundError(
            f"COCO annotations not found: {train_json}. "
            f"Run yolo_to_coco(prepared_dir, classes) before training."
        )

    # Derive class info from the COCO categories (category_id == class_id + 1).
    categories = json.loads(train_json.read_text())["categories"]
    class_names = {c["id"]: c["name"] for c in categories}
    num_classes = len(categories) + 1                        # + background

    model = _load_torch_detector(train_cfg, num_classes)
    if train_cfg.resume_checkpoint:
        warm_start_from_checkpoint(model, train_cfg.resume_checkpoint)
    model.to(device)

    # Datasets / loaders. drop_last (when we can afford it) protects models
    # with BatchNorm (e.g. SSDLite) from crashing on a trailing batch of 1.
    batch = train_cfg.batch_size if train_cfg.batch_size and train_cfg.batch_size > 0 else 8
    pin = is_gpu_device(device)
    train_ds = CocoDetection(prepared_dir / "train" / "images", train_json)
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True,
                              num_workers=train_cfg.num_workers, pin_memory=pin,
                              collate_fn=detection_collate_fn,
                              drop_last=len(train_ds) > batch)
    val_ds = val_loader = coco_gt = None
    if val_json.exists():
        val_ds = CocoDetection(prepared_dir / "val" / "images", val_json)
        val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False,
                                num_workers=train_cfg.num_workers, pin_memory=pin,
                                collate_fn=detection_collate_fn,
                                drop_last=len(val_ds) > batch)
        # Build the COCO ground-truth once (reused every epoch for mAP).
        import contextlib, io
        from pycocotools.coco import COCO
        with contextlib.redirect_stdout(io.StringIO()):
            coco_gt = COCO(str(val_json))

    optimizer = _build_optimizer([p for p in model.parameters() if p.requires_grad], train_cfg)

    proj_cfg.logs_dir.mkdir(parents=True, exist_ok=True)
    proj_cfg.weights_dir.mkdir(parents=True, exist_ok=True)
    log_path = proj_cfg.logs_dir / "training_log.csv"
    best_dst = proj_cfg.weights_dir / "best.pt"

    # Pre-training diagnostic: inputs + ground-truth boxes (Ultralytics train_batch0).
    # Show positive (labelled) chips first so the mosaic isn't all negatives.
    save_sample_batch(train_ds, proj_cfg.logs_dir / "train_batch0.png",
                      n=train_cfg.n_log_samples, class_names=class_names,
                      indices=_positive_first_indices(train_ds))

    def _save_bundle():
        torch.save({
            "model_type": train_cfg.model_type,
            "variant": variant_of(train_cfg),
            "num_classes": num_classes,
            "class_names": class_names,
            "state_dict": model.state_dict(),
        }, best_dst)

    # Higher-is-better score for checkpointing: val mAP50 if we have a val set,
    # else negative train loss (so "maximize" still works without a val set).
    best_score = float("-inf")
    epochs_no_improve = 0

    total_batches = len(train_loader)

    # --- Stability aids (a random detection head on a pretrained backbone is
    # prone to exploding gradients early on, for both Faster R-CNN and SSD) ---
    # Linear LR warmup over the first epoch ramps the LR up from near-zero so the
    # first noisy gradients don't blow up the weights.
    warmup_iters = min(1000, max(1, total_batches - 1))
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1e-3, total_iters=warmup_iters)
    GRAD_CLIP_NORM = 1.0                          # gradient-norm clipping ceiling
    global_step = 0

    for epoch in range(train_cfg.epochs):
        model.train()
        running, nb, skipped = 0.0, 0, 0
        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

            # NaN/Inf guard: skip the step instead of poisoning every weight.
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                skipped += 1
                if epoch == 0 and global_step < warmup_iters:
                    warmup.step()
                global_step += 1
                continue

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()

            if epoch == 0 and global_step < warmup_iters:
                warmup.step()
            global_step += 1

            running += float(loss.item())
            nb += 1
            _train_progress(epoch + 1, train_cfg.epochs, nb, total_batches,
                            running / nb)

        if skipped:
            print(f"  [warn] epoch {epoch + 1}: skipped {skipped} non-finite-loss batch(es)")

        train_loss = running / max(nb, 1)
        val_loss = _val_loss(model, val_loader, device)

        metrics = {"train/loss": train_loss, "val/loss": val_loss}
        if val_ds is not None:
            metrics.update(_evaluate_coco(model, val_ds, coco_gt, device,
                                          iou_threshold=train_cfg.iou_threshold))

        log_epoch_metrics(metrics, epoch, log_path, TORCH_DETECTION_METRIC_KEYS)
        if val_ds is not None:
            print(f"    -> train/loss={train_loss:.4f}  val/loss={val_loss:.4f}  "
                  f"mAP50={metrics['val/mAP50']:.4f}  mAP50-95={metrics['val/mAP50-95']:.4f}  "
                  f"P={metrics['val/precision']:.4f}  R={metrics['val/recall']:.4f}")
        else:
            print(f"    -> train/loss={train_loss:.4f}")

        # Checkpoint / early stopping on val mAP50 (or -train_loss without a val set).
        score = metrics["val/mAP50"] if val_ds is not None else -train_loss
        if score > best_score:
            best_score = score
            epochs_no_improve = 0
            _save_bundle()
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= train_cfg.patience:
                print(f"  early stopping at epoch {epoch + 1} (no improvement "
                      f"for {train_cfg.patience} epochs)")
                break

    # Reload best weights for the final evaluation + diagnostics.
    if best_dst.exists():
        model.load_state_dict(torch.load(best_dst, map_location=device)["state_dict"])

    # Final evaluation on the held-out TEST split, using the best weights.
    test_metrics = {}
    test_json = prepared_dir / "test" / "annotations.json"
    if test_json.exists():
        try:
            test_ds = CocoDetection(prepared_dir / "test" / "images", test_json)
            if len(test_ds) > 0:
                import contextlib, io
                from pycocotools.coco import COCO
                with contextlib.redirect_stdout(io.StringIO()):
                    test_gt = COCO(str(test_json))
                tm = _evaluate_coco(model, test_ds, test_gt, device,
                                    iou_threshold=train_cfg.iou_threshold)
                test_metrics = {"test/mAP50": tm["val/mAP50"],
                                "test/mAP50-95": tm["val/mAP50-95"],
                                "test/precision": tm["val/precision"],
                                "test/recall": tm["val/recall"]}
                print(f"  TEST (best weights): mAP50={tm['val/mAP50']:.4f}  "
                      f"mAP50-95={tm['val/mAP50-95']:.4f}  "
                      f"P={tm['val/precision']:.4f}  R={tm['val/recall']:.4f}")
        except Exception as e:
            print(f"  [warn] test-set evaluation failed: {e}")

    # Post-training diagnostics (don't let a plotting error abort training).
    try:
        plot_training_curves(log_path, proj_cfg.logs_dir / "results.png",
                             TORCH_DETECTION_METRIC_KEYS)
        if val_ds is not None:
            save_sample_batch(val_ds, proj_cfg.logs_dir / "val_pred.png",
                              n=train_cfg.n_log_samples, model=model, device=device,
                              class_names=class_names, score_threshold=0.5,
                              indices=_positive_first_indices(val_ds))
            plot_confusion_matrix(val_ds, model, class_names,
                                  proj_cfg.logs_dir / "confusion_matrix.png",
                                  device=device, iou_threshold=train_cfg.iou_threshold)
    except Exception as e:
        print(f"  [warn] diagnostics failed: {e}")

    summary_extra = {"best_val_mAP50": best_score} if val_ds is not None else {}
    summary_extra.update(test_metrics)
    save_training_summary(None, train_cfg, proj_cfg, extra=summary_extra)
    print(f"Training complete. Best weights: {best_dst}  (best val/mAP50={best_score:.4f})"
          if val_ds is not None else
          f"Training complete. Best weights: {best_dst}")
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
    elif train_cfg.model_type in ("frcnn", "ssd"):
        # For torch models the data_yaml is the prepared dir (holds COCO jsons).
        return train_torch_detector(data_yaml, train_cfg, proj_cfg, device)
    else:
        raise ValueError(
            f"Unsupported model type: '{train_cfg.model_type}'. "
            f"Currently supported: 'yolo', 'rtdetr', 'frcnn', 'ssd'"
        )