# ODEON

**Object Detection on Earth Observation for aNtiquity** — a pipeline for training and running object detection models on satellite and aerial imagery, designed specifically for archaeological feature detection.

ODEON handles the full workflow: from raw GeoTIFFs and labeled GeoJSON files to trained models and predictions.

## Quick Start

This installation guide is outdated — install with venv and git instead.

First download or clone via git the codebase to your local machine:
```bash
git clone https://github.com/shihr2003/ODEON.git
```

To update, use:
First download or clone via git the codebase to your local machine:
```bash
git pull
```

Install the requirements by using the following command (or in a conda env):
```bash
pip install -r requirements.txt
```

Run the program:
```bash
python main.py
```

You'll be prompted to choose between the **full pipeline** (data prep through inference) or **inference only** (run a trained model on new images). We'll add training-only pipeline in the future.

## What You Need

Before running ODEON, you will need three things:

- **Raster images** — GeoTIFF files (`.tif`) of your study area
- **Labels** — a GeoJSON file with polygon geometries
- **Classes file** — a plain .txt file mapping class IDs to names:
  ```
  0 Fort
  1 Mound
  2 Road
  ```

ODEON will handle CRS reprojection automatically (matching your labels to the CRS of the rasters).

## Pipeline Stages

### 1–2. Project Setup

You pick a project name and output directory. ODEON creates the folder structure.

You'll also set a **master random seed** (default `42`) that ensures consistent results across runs.

### 3. Data Import

Point ODEON at your raster directory, labels GeoJSON, and classes file. It reads all `.tif` files, parses your labels, and reprojects everything to a common CRS.

### 4. Chip Generation

ODEON cuts your large rasters into training-sized chips.

**Positive chips** are extracted around labeled features:

| Parameter | Default | What it does |
|-----------|---------|--------------|
| `chip_size` | 512 | Chip dimensions in pixels (64–2048) |
| `rand_offset_max` | 50% of chip size | Random offset so features aren't always centered |
| `nodata_max_fraction` | 0.25 | Reject chips with more than 25% nodata pixels |

**Negative chips** are randomly sampled from background areas:

| Parameter | Default | What it does                                   |
|-----------|---------|------------------------------------------------|
| `neg_count` | 100 | number of background chips                     |
| `min_distance_px` | 1000 | Minimum pixel distance from any positive chip  |
| `hard_negative_path` | None | Optional GeoJSON of known false-positive areas |

All chips are saved as geo-referenced GeoTIFFs.

### 5. Data Split

Splits chips into train, validation, and test sets.

| Parameter | Default | What it does                                                                  |
|-----------|---------|-------------------------------------------------------------------------------|
| `train_ratio` | 0.7     | Fraction for training                                                         |
| `val_ratio` | 0.2     | Fraction for validation                                                       |
| `test_ratio` | Auto    | Fraction for testing                                                          |
| `stratify_by_class` | True    | Keeps class distribution (including negative examples) balanced across splits |

### 6. Class Balancing

Archaeological datasets tend to be heavily imbalanced. ODEON offers several strategies you can combine:

| Strategy | Default | What it does                                         |
|----------|---------|------------------------------------------------------|
| Weighted loss | On | Assigns inverse-frequency weights to each class      |
| Oversampling | 1.0x (off) | Duplicates minority class chips                      |
| Undersampling | 1.0x (off) | Removes majority class chips                         |
| Auto ratio | On | Automatically balances classes to the median count   |
| Focal loss gamma | 0.0 (off) | Focuses training on hard examples (Ultralytics only) |

### 7. Augmentation

Generates augmented copies of **training** chips using bbox-safe transforms via Albumentations.

| Parameter | Default | What it does |
|-----------|---------|--------------|
| `horizontal_flip` | On | Random horizontal flip |
| `vertical_flip` | On | Random vertical flip |
| `random_rotate_degrees` | 0 | Max rotation angle (0–180) |
| `random_brightness` | 0.2 | Brightness jitter range |
| `random_contrast` | 0.2 | Contrast jitter range |
| `gaussian_noise_std` | 0.02 | Gaussian noise standard deviation |
| `n_augmentations` | 2 | Augmented copies per training chip |

### 8. Training

Pick a model and configure training.

| Parameter | Default | What it does |
|-----------|---------|--------------|
| `model_type` | yolo    | `yolo` or `rtdetr` |
| `epochs` | 300     | Training epochs |
| `batch_size` | -1      | Batch size (-1 for auto based on GPU memory) |
| `learning_rate` | 0.001   | Initial learning rate |
| `optimizer` | AdamW   | AdamW, SGD, or Adam |
| `patience` | 10      | Early stopping patience (epochs without improvement) |
| `iou_threshold` | 0.5     | IoU threshold for mAP calculation |
| `weight_decay` | 0.0     | L2 regularization |
| `dropout` | 0.0     | Dropout rate |
| `pretrained` | True    | Start from COCO pretrained weights |
| `num_workers` | 4       | Dataloader workers |

Training outputs `best.pt` (model weights), a per-epoch CSV log, and a JSON summary with final metrics.

### 9. Inference

Runs sliding-window inference over full-size raster images.

| Parameter | Default | What it does |
|-----------|---------|--------------|
| `tile_size` | 512     | Sliding window size in pixels |
| `overlap` | 0.1     | Overlap between adjacent tiles (0–0.5) |
| `confidence_threshold` | 0.5     | Minimum confidence to keep a detection |
| `nms_iou_threshold` | 0.3     | IoU threshold for non-maximum suppression |
| `batch_size` | 8       | Batch size for GPU inference |

Predictions are automatically converted from tile-relative pixel coordinates to full-image geo-coordinates, merged across overlapping tiles, and filtered with per-class NMS.

### 10. Export and Visualization

Choose one or more output formats:

- **GeoJSON** — polygons with class labels, confidence scores, and geographic coordinates
- **CSV** — tabular format with bounding box coordinates
- **PNG** — visualization overlay on the original raster image

## Supported Models

### YOLO11

| Variant | Size | Default image size |
|---------|------|--------------------|
| `yolo11n` | Nano | 512 |
| `yolo11s` | Small | 512 |
| `yolo11m` | Medium (default) | 512 |
| `yolo11l` | Large | 512 |
| `yolo11x` | Extra-large | 512 |

### RT-DETR

| Variant | Backbone | Default image size |
|---------|----------|--------------------|
| `rtdetr-l` | Default (default) | 640 |
| `rtdetr-x` | Default | 640 |
| `rtdetr-resnet50` | ResNet-50 | 640 |
| `rtdetr-resnet101` | ResNet-101 | 640 |

### Faster-R-CNN

## Dependencies

Core requirements (see `requirements.txt`):

- PyTorch (with CUDA 12.6 support)
- Ultralytics (YOLO/RT-DETR)
- Rasterio (GeoTIFF I/O)
- GeoPandas & Shapely (vector data)
- Albumentations (augmentation)
- OpenCV (image processing)
- Rich (CLI interface)
- NumPy, SciPy, PyYAML

GPU is recommended — ODEON auto-detects CUDA availability and falls back to CPU.
