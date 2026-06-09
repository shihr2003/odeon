"""
Plotting / drawing helpers to visualize torch training processes.

Reproduces the kind of diagnostics Ultralytics writes
(input batches with labels, prediction overlays, training curves, confusion
matrix) for the torchvision detectors (Faster R-CNN / SSD).

Convention: `labels` are torchvision labels (== COCO category_id == class_id + 1,
with 0 reserved for background). `class_names` maps label -> display
name (e.g. {1: "square", 2: "truncated", 3: "eroded"}).

Author: Claude
Date: June 8, 2026
"""

import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.ops import box_iou

from config import *

_PALETTE = [
    (255, 56, 56), (56, 255, 56), (56, 56, 255), (255, 178, 29),
    (255, 56, 255), (29, 178, 255), (178, 255, 29), (255, 112, 31),
]

def _to_numpy(x):
    """Tensor/list/array -> numpy array (on CPU)."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

def _to_uint8_hwc(image) -> np.ndarray:
    """
    Accepts a chip as (H,W,3) uint8/float OR a torch (3,H,W) float[0,1] tensor.
    Returns a contiguous (H,W,3) uint8 RGB array.
    """
    if isinstance(image, torch.Tensor):
        arr = image.detach().cpu().numpy()
        if arr.ndim == 3 and arr.shape[0] in (1, 3):          # CHW -> HWC
            arr = np.transpose(arr, (1, 2, 0))
    else:
        arr = np.asarray(image)

    if arr.ndim == 2:                                          # grayscale -> RGB
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)

    if arr.dtype != np.uint8:                                  # assume float in [0,1]
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr[:, :, :3])


def _color_for(label: int) -> tuple:
    return _PALETTE[int(label) % len(_PALETTE)]


def draw_boxes_on_chips(img_hwc: np.ndarray, boxes_xyxy, labels, class_names,
                        conf_scores=None, color=None) -> np.ndarray:
    """
    Draw labelled boxes on a single chip and return the annotated (H,W,3) uint8 image.

    img_hwc:     (H,W,3) image OR a (3,H,W) float tensor (auto-converted).
    boxes_xyxy:  [N,4] pixel-space xyxy boxes.
    labels:      [N] integer labels (keys into class_names).
    class_names: {label:int -> name:str}; falls back to str(label) if missing.
    conf_scores: optional [N] confidences appended to the caption.
    color:       optional fixed RGB; if None, color is per-class.
    """
    import cv2

    img = _to_uint8_hwc(img_hwc).copy()
    boxes = _to_numpy(boxes_xyxy).reshape(-1, 4)
    labels = _to_numpy(labels).reshape(-1).astype(int)
    scores = None if conf_scores is None else _to_numpy(conf_scores).reshape(-1)
    names = class_names or {}

    for i, (box, label) in enumerate(zip(boxes, labels)):
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        c = color if color is not None else _color_for(label)
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)

        caption = str(names.get(int(label), int(label)))
        if scores is not None:
            caption = f"{caption} {scores[i]:.2f}"

        (tw, th), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        ytop = max(0, y1 - th - 3)
        cv2.rectangle(img, (x1, ytop), (x1 + tw + 2, ytop + th + 3), c, -1)
        cv2.putText(img, caption, (x1 + 1, ytop + th),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)

    return img


@torch.no_grad()
def save_sample_batch(dataset, out_path, n=8, model=None, device=None,
                      class_names=None, score_threshold=0.5, indices=None) -> Path:
    """
    Take `n` items from a dataset, draw boxes, tile into a grid mosaic, save PNG.

    - Ground-truth boxes are always drawn in green.
    - If `model` is given, its predictions (score >= score_threshold) are drawn in red
      with confidences (the analogue of Ultralytics' val_batch*_pred.jpg). GT-only
      (model=None) is the analogue of train_batch0.jpg.
    - `indices`: optional explicit item order (e.g. positives-first) so the mosaic isn't
      dominated by whichever class happens to sort first on disk. Defaults to 0..n-1.
    Returns out_path.
    """
    out_path = Path(out_path)
    if indices is None:
        indices = list(range(len(dataset)))
    chosen = list(indices)[:n]
    if model is not None:
        model.eval()
        if device is not None:
            model.to(device)

    panels = []
    captions = []
    for i in chosen:
        image, target = dataset[i]
        gt = draw_boxes_on_chips(image, target["boxes"], target["labels"],
                                 class_names, color=(56, 255, 56))   # GT = green
        caption = f"#{i}  GT={target['boxes'].shape[0]}"

        if model is not None:
            img_t = image if isinstance(image, torch.Tensor) else torch.as_tensor(image)
            if device is not None:
                img_t = img_t.to(device)
            pred = model([img_t])[0]
            keep = pred["scores"] >= score_threshold
            gt = draw_boxes_on_chips(gt, pred["boxes"][keep], pred["labels"][keep],
                                     class_names, conf_scores=pred["scores"][keep],
                                     color=(255, 56, 56))               # pred = red
            caption += f"  pred={int(keep.sum())}"

        panels.append(gt)
        captions.append(caption)

    if not panels:
        raise ValueError("Dataset is empty; nothing to plot.")

    cols = int(math.ceil(math.sqrt(len(panels))))
    rows = int(math.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = np.array(axes).reshape(-1)
    for ax, panel, cap in zip(axes, panels, captions):
        ax.imshow(panel)
        ax.set_title(cap, fontsize=8)
        ax.axis("off")
    for ax in axes[len(panels):]:
        ax.axis("off")

    title = "GT (green)" + (" vs prediction (red)" if model is not None else "")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _read_log_csv(log_csv: Path) -> dict[str, list[float]]:
    """Read a metrics CSV into {column: [float or nan, ...]}."""
    columns: dict[str, list[float]] = {}
    with open(log_csv, newline="") as f:
        reader = csv.DictReader(f)
        for field in reader.fieldnames or []:
            columns[field] = []
        for row in reader:
            for field, value in row.items():
                try:
                    columns[field].append(float(value))
                except (TypeError, ValueError):
                    columns[field].append(float("nan"))
    return columns


def plot_training_curves(log_csv: Path, out_path, metric_keys: list[str]) -> Path:
    """
    Plot loss and metric curves from a training_log.csv (analogue of results.png).
    """
    out_path = Path(out_path)
    columns = _read_log_csv(log_csv)

    epochs = columns.get("epoch")
    if epochs is None:
        any_col = next(iter(columns.values()), [])
        epochs = list(range(len(any_col)))

    def has_data(key):
        return key in columns and any(not math.isnan(v) for v in columns[key])

    loss_keys = [k for k in metric_keys if "loss" in k.lower() and has_data(k)]
    metric_only = [k for k in metric_keys if "loss" not in k.lower() and has_data(k)]

    fig, (ax_loss, ax_metric) = plt.subplots(1, 2, figsize=(12, 5))

    for key in loss_keys:
        ax_loss.plot(epochs, columns[key], marker="o", markersize=3, label=key)
    ax_loss.set_title("Losses")
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("loss")
    if loss_keys:
        ax_loss.legend(fontsize=8)
    ax_loss.grid(True, alpha=0.3)

    for key in metric_only:
        ax_metric.plot(epochs, columns[key], marker="o", markersize=3, label=key)
    ax_metric.set_title("Metrics")
    ax_metric.set_xlabel("epoch")
    ax_metric.set_ylabel("value")
    if metric_only:
        ax_metric.legend(fontsize=8)
    ax_metric.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path


@torch.no_grad()
def plot_confusion_matrix(dataset, model, class_names, out_path, device=None,
                          iou_threshold=0.5, score_threshold=0.5) -> Path:
    """
    Build and save a detection confusion matrix (analogue of Ultralytics'
    confusion_matrix.png) by matching predictions to ground truth by IoU.

    class_names: {label:int -> name:str}. The matrix is ordered by sorted labels,
    with an extra "background" row/col for false negatives / false positives.
    Returns out_path.
    """
    out_path = Path(out_path)
    model.eval()
    if device is not None:
        model.to(device)

    ordered = sorted(class_names)                       # e.g. [1, 2, 3]
    label_to_idx = {label: i for i, label in enumerate(ordered)}
    k = len(ordered)
    bg = k                                              # background index
    cm = np.zeros((k + 1, k + 1), dtype=np.int64)       # rows=truth, cols=pred

    for i in range(len(dataset)):
        image, target = dataset[i]
        img_t = image if isinstance(image, torch.Tensor) else torch.as_tensor(image)
        if device is not None:
            img_t = img_t.to(device)
        pred = model([img_t])[0]

        keep = pred["scores"] >= score_threshold
        p_boxes = pred["boxes"][keep].cpu()
        p_labels = pred["labels"][keep].cpu().tolist()
        g_boxes = target["boxes"].cpu()
        g_labels = target["labels"].cpu().tolist()

        matched_gt = set()
        if len(p_boxes) and len(g_boxes):
            ious = box_iou(p_boxes, g_boxes).numpy()
        else:
            ious = np.zeros((len(p_boxes), len(g_boxes)))

        # predictions sorted high->low score already (torchvision default)
        for pi, p_label in enumerate(p_labels):
            gj = int(np.argmax(ious[pi])) if len(g_boxes) else -1
            if gj >= 0 and gj not in matched_gt and ious[pi, gj] >= iou_threshold:
                matched_gt.add(gj)
                cm[label_to_idx.get(g_labels[gj], bg),
                   label_to_idx.get(p_label, bg)] += 1
            else:
                cm[bg, label_to_idx.get(p_label, bg)] += 1        # false positive

        for gj, g_label in enumerate(g_labels):                   # false negatives
            if gj not in matched_gt:
                cm[label_to_idx.get(g_label, bg), bg] += 1

    tick_labels = [str(class_names[l]) for l in ordered] + ["background"]
    fig, ax = plt.subplots(figsize=(1.4 * (k + 1) + 2, 1.4 * (k + 1) + 2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(k + 1), tick_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(k + 1), tick_labels, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Truth")
    ax.set_title("Confusion matrix")
    thresh = cm.max() / 2 if cm.max() else 0
    for r in range(k + 1):
        for c in range(k + 1):
            ax.text(c, r, int(cm[r, c]), ha="center", va="center", fontsize=8,
                    color="white" if cm[r, c] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path