# ODEON

**Object Detection on Earth Observation for aNtiquity** — a pipeline for training and running computer-vision models on satellite and aerial imagery, designed specifically for archaeological feature detection.

ODEON handles the full workflow: from raw GeoTIFFs and labeled GeoJSON files to trained models and predictions. Since 0.3 it is a **two-stage** solution: object detection (OD) finds archaeological features, and an optional **multi-attribute (MA) classifier** labels each found feature with attributes (e.g. a mound containing architecture, erosion gullies, truncation, holloways).

## Quick Start

First download or clone via git the codebase to your local machine:
```bash
git clone https://github.com/shihr2003/ODEON.git
```

Install the requirements by using the following command (or in a conda env):
```bash
pip install -r requirements.txt
```

Run the program:
```bash
python main.py
```

## Workflow Choices
You'll be prompted to choose one of six workflows:

1. **Full Pipeline** — data prep → OD training → MAC training → inference → export
2. **Chip Preparation** — chips → split → balance → augment → a reusable, model-agnostic prepared dataset
3. **Train OD Model** — train any supported detector on an existing prepared dataset (no chip regeneration)
4. **OD Inference** — run trained weights on new images, optionally exporting detection crops
5. **Train MAC Classifier** — train the multi-attribute classifier on an existing prepared dataset
6. **MAC Inference** — classify attributes on cropped feature chips (from OD's crop export or hand-prepared)

## ODEON Web — the browser workbench

Alongside the CLI, ODEON ships a local web app for the human-in-the-loop
parts of the pipeline:

```bash
python -m webapp
```

This starts a local server (default http://127.0.0.1:8000) and opens your
browser. No build step, no internet connection and no extra tooling required —
the frontend is plain HTML/CSS/JS served by FastAPI.

What you can do there:

- **Projects** — register any prepared dataset (the folder holding
  `manifest.json`) as a named project and switch between them.
- **Overview** — dataset dashboard: split sizes, class distribution, box
  counts and attribute-labeling progress.
- **Review chips** — browse every generated chip with box overlays; filter by
  split, class, positives/negatives or augmented copies.
- **Edit bounding boxes** — a Roboflow-style editor (draw, move, resize,
  re-class, delete, undo/redo, zoom/pan, keyboard shortcuts). Saving updates
  the YOLO label file, the dataset manifest **and** the COCO annotations
  together, so every model trains on the corrected boxes. Augmented copies are
  read-only — edit the source chip instead.
- **Label attributes** — tri-state (present / absent / unknown) labeling of
  MA attributes over context-padded feature crops, with a keyboard-first
  zoom view. Values land in `manifest.json`, exactly where MA training reads
  them; you can also add new attribute columns here.

Heavy compute (chip generation, training, inference) stays in `python
main.py`; the web app reads and edits the same project folders, so the two
can be used side by side.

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

Optionally, the labels GeoJSON may carry **attribute columns** for the MA stage — boolean-like per-feature properties (values `0/1`, `true/false`, `yes/no`; blank = unknown), e.g. `architecture`, `erosion_gully`, `truncation`, `holloway`. ODEON auto-detects such columns and asks you to confirm them. If your data has no attributes, you can annotate later via the MA annotation template (see below).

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

Pick a model and configure training. Training always starts from a prepared dataset directory — either the one just created (full pipeline) or any earlier one (Train OD workflow).

| Parameter | Default | What it does |
|-----------|---------|--------------|
| `model_type` | yolo    | `yolo`, `rtdetr`, `frcnn`, or `ssd` |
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

OD inference can also **export detection crops** — one context-padded PNG per detection plus a `crops_index.csv` with geo metadata. This is the input to the MA-inference workflow (and lets you inspect or filter the crops in between). In the full pipeline, when an MA model exists, detections are classified automatically and the exports gain `attr_*` columns.

### 10. Export and Visualization

Choose one or more output formats:

- **GeoJSON** — polygons with class labels, confidence scores, geographic coordinates, and (after MA classification) one `attr_<name>` probability column per attribute
- **CSV** — tabular format with bounding box coordinates (incl. `attr_*` columns when present)
- **PNG** — visualization overlay on the original raster image

### 11. Multi-Attribute Classification (MAC)

The MAC stage answers "what does this feature contain?" for every detected feature — one shared multi-label classifier (default: ResNet-50, ImageNet pretrained) over per-feature crops with a configurable context margin (default 50% of the bbox size per side).

**Where the attribute labels come from — two flexible paths:**

1. **Attribute columns in your labels GeoJSON** (detected during data preparation, stored in the dataset manifest). Blank cells mean "unlabeled" and are masked out of the training loss, so partially annotated datasets still train.
2. **The annotation template** — if your data has no attributes, the Train-MA workflow exports `ma_annotations.csv` (one row per labeled feature with full metadata: class, source image, geo coordinates, crop thumbnail path) plus a folder of crop thumbnails. Fill the attribute cells in Excel/QGIS (`1/0`, `yes/no`; blank = unknown), then re-run the workflow and import the CSV.

**MAC training** (workflow 5) crops labeled features from the prepared chips — optionally including the offline-augmented copies, whose boxes stay linked to their source features — and logs per-epoch loss, macro-F1, precision and recall, with early stopping on validation macro-F1. Weights are saved as `ma_best.pt`.

**MAC inference** (workflow 6) reads any folder of cropped chips, writes `ma_predictions.csv` (per-attribute probability + 0/1 decision), and — when the folder came from OD's crop export — a geo-referenced `ma_predictions.geojson` with the detections and their attributes.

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

### Faster R-CNN

| Variant | Backbone | Default image size |
|---------|----------|--------------------|
| `fasterrcnn_resnet50_fpn` | ResNet-50 FPN (default) | 512 |
| `fasterrcnn_resnet50_fpn_v2` | ResNet-50 FPN v2 | 512 |
| `fasterrcnn_mobilenet_v3_large_fpn` | MobileNetV3-L FPN | 512 |
| `fasterrcnn_mobilenet_v3_large_320_fpn` | MobileNetV3-L FPN (320) | 512 |

### SSD

| Variant | Backbone | Default image size |
|---------|----------|--------------------|
| `ssd300_vgg16` | VGG-16 (default) | 512 |
| `ssdlite320_mobilenet_v3_large` | MobileNetV3-L (lightweight) | 512 |

### MA Classifier

| Backbone | Notes |
|----------|-------|
| `resnet50` | Default — strong general-purpose choice |
| `resnet18` | Lightweight, fast on CPU |
| `convnext_tiny` | Modern ConvNet alternative |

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
