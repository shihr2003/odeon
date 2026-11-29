# ODEON

**ODEON** (**O**bject **D**etection on **E**arth **O**bservation for a**N**tiquity) is a computer-vision pipeline for training archaeological site detection models on satellite, aerial, and geophysical imagery.

## Updates

**`v0.3.1`**: Since 0.3, ODEON is a two-stage workflow. It now supports object detection (OD) that finds archaeological features and an optional multi-attribute (MA) classifier that labels each detected sites with attributes (*e.g.*, an artificial mound or *tell* containing rampart, erosion gullies, etc.). We now also have a preliminary web-based front end, although we recommend using the command-line interface (CLI) for now (see [Quick Start]).

## Quick Start

For archaeologists with little familiarity with similar CLI applications, we recommend using [uv](https://docs.astral.sh/uv/getting-started/installation/), a small tool that installs Python and manages dependencies on both macOS and Windows, to set up ODEON.

First download or clone via git the codebase to your local machine in Terminal (macOS) or PowerShell (Windows). You can also download `ZIP` and uncompress it to your local machine.

``` bash
git clone https://github.com/shihr2003/ODEON.git
```

To update, use:

``` bash
git pull
```

Follow the next steps based on your system to download uv, create a virtual environment, and run ODEON.

### MacOS

To install uv in macOS, use `curl` to download the script and execute it with `sh` in Terminal:

``` bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Restart your Terminal. Navigate to your ODEON folder by using `cd`; make sure to replace the directory below with the correct path in your computer.

``` bash
cd /Users/Downloads/odeon-main
```

In your folder, create a virtual environment (venv) with a name such as `odeon`:

``` bash
uv venv odeon
```

Activate your venv with the following script:

``` bash
source .venv/bin/activate
```

Install [Dependencies]:

``` bash
uv pip install -r requirements.txt
```

Finally, run ODEON program by using `uv`:

``` bash
uv run main.py
```

Wait for ODEON to run. This may take a while.

### Windows

In Windows, open PowerShell, and use `irm` to download the script and execute it with `iex`:

``` bash
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Restart PowerShell and navigate to the directory of ODEON by using `cd`. Replace the folder path with yours:

``` bash
cd C:\Users\Username\Documents\odeon-main
```

In your folder, create a virtual environment (venv) with a name such as `odeon`:

``` bash
uv venv odeon
```

Activate your venv with the following script:

``` bash
.venv\Scripts\Activate.ps1
```

Install [Dependencies]:

``` bash
uv pip install -r requirements.txt
```

Finally, run ODEON program by using `uv`:

``` bash
uv run --python 3.13 --with-requirements requirements.txt main.py
```

Wait for ODEON to run. This may take a while.

### Web Front End (testing)

Since 0.3, we have included a very preliminary web-based front end that helps you visualize project configs and prepared datasets. This however needs more testing. To access this, run ODEON using the following script. This will start a local server (default <http://127.0.0.1:8000>) and opens your browser.

``` bash
uv run -m webapp
```

## Workflow Choices

![*ODEON CLI*](images/clipboard-3857241752.png)

You will be prompted to choose one of seven workflows. Please note that for workflows 3-7, you will be able to select prepared dataset by providing ODEON with the correct path.

1.  **Full Pipeline** — data prep → augment → OD training → MA training → inference → export
2.  **Chip Preparation** — chips → split → balance → a reusable prepared dataset
3.  **Augment Dataset** — prepared dataset (step 2) → augment → a reusable augmented dataset
4.  **Train OD Model** — train any [Supported Models] on an existing dataset
5.  **OD Inference** — run trained weights on new images
6.  **Train MA Classifier** — train multi-attribute classifier
7.  **MA Inference** — classify attributes on cropped feature chips

## What You Need

Before running ODEON, you will need three things:

- **Raster images** — Single or multiple GeoTIFF files (`.tif`) of your study area in one folder. This can include orthorectified historical, satellite, LiDAR, and geophysical images.

- **Labels** — a GeoJSON file (`.geojson`) with polygon geometries, each contains a `class` attribute.

- **Classes file** — a plain .txt file mapping class IDs (column `class`) to names:

  ```         
  0 Fort
  1 Mound
  2 Road
  ```

Optionally, the labels GeoJSON may carry **attribute columns** for the MA stage — boolean-like per-feature properties (values `0/1`, `true/false`, `yes/no`; blank = unknown), *e.g.* `architecture`, `erosion_gully`, and `truncation`. ODEON auto-detects such columns and asks you to confirm them.

![*Attribute column detection*](images/clipboard-2122065546.png)

Optionally, the labels GeoJSON may carry a **source image column**. This is to prevent slightly offset rasters that are overlapping. In our tests, we specify the `.tif` from which we label the archaeological site.

ODEON will handle CRS reprojection automatically (matching your labels to the CRS of the rasters).

## Pipeline

### Project Setup

You pick a project name and output directory. ODEON creates the folder structure.

You'll also set a **master random seed** (default `42`) that ensures consistent results across runs.

### Data Import

Point ODEON at your raster directory, labels GeoJSON, and classes file. It reads all `.tif` files, parses your labels, and reprojects everything to a common CRS.

### Chip Generation

ODEON cuts your large rasters into training-sized chips.

**Positive chips** are extracted around labeled features:

| Parameter | Default | What it does |
|------------------------|------------------------|------------------------|
| `chip_size` | 512 | Chip dimensions in pixels (64–2048) |
| `rand_offset_max` | 50% of chip size | Random offset so features aren't always centered |
| `nodata_max_fraction` | 0.25 | Reject chips with more than 25% nodata pixels |

**Negative chips** are randomly sampled from background areas:

| Parameter | Default | What it does |
|------------------------|------------------------|------------------------|
| `neg_count` | 100 | number of background chips |
| `min_distance_px` | 1000 | Minimum pixel distance from any positive chip |
| `hard_negative_path` | None | Optional point GeoJSON of known false-positive areas |

All chips are saved as georeferenced GeoTIFFs in `pos` and `neg` folders.

![*An example of chip settings*](images/clipboard-3801502423.png)

### Data Split

Splits chips into train, validation, and test sets.

| Parameter | Default | What it does |
|------------------------|------------------------|------------------------|
| `train_ratio` | 0.7 | Fraction for training |
| `val_ratio` | 0.2 | Fraction for validation |
| `test_ratio` | 1-`train_ratio`-`val_ratio` | Fraction for testing |
| `stratify_by_class` | True | Keeps class distribution (including background examples) balanced across splits |

### Class Balancing

Archaeological datasets tend to be heavily imbalanced. ODEON offers several strategies you can combine:

| Strategy | Default | What it does |
|------------------------|------------------------|------------------------|
| Weighted loss | On | Assigns inverse-frequency weights to each class |
| Oversampling | 1.0x (off) | Duplicates minority class chips |
| Undersampling | 1.0x (off) | Removes majority class chips |
| Auto ratio | On | Automatically balances classes to the median count |
| Focal loss gamma | 0.0 (off) | Focuses training on hard examples (Ultralytics only) |

### Augmentation

Generates augmented copies of training chips using [Albumentations](https://albumentations.ai/). The pipeline goes through all strategies enabled with a probability of 0.5, until the number of augmented copies is met.

| Parameter               | Default | What it does                       |
|-------------------------|---------|------------------------------------|
| `horizontal_flip`       | On      | Random horizontal flip             |
| `vertical_flip`         | On      | Random vertical flip               |
| `random_rotate_degrees` | 0       | Max rotation angle (0–180)         |
| `random_brightness`     | 0.2     | Brightness jitter range            |
| `random_contrast`       | 0.2     | Contrast jitter range              |
| `gaussian_noise_std`    | 0.02    | Gaussian noise standard deviation  |
| `n_augmentations`       | 2       | Augmented copies per training chip |

### Training

Pick a model and configure training hyperparameters.

| Parameter | Default | What it does |
|------------------------|------------------------|------------------------|
| `model_type` | yolo | `yolo`, `rtdetr`, `frcnn`, or `ssd` |
| `epochs` | 300 | Training epochs |
| `batch_size` | -1 | Batch size (-1 for auto based on GPU memory) |
| `learning_rate` | 0.001 | Initial learning rate |
| `optimizer` | AdamW | AdamW, SGD, or Adam |
| `patience` | 10 | Early stopping patience (epochs without improvement) |
| `iou_threshold` | 0.5 | IoU threshold for mAP calculation |
| `weight_decay` | 0.0 | L2 regularization |
| `dropout` | 0.0 | Dropout rate |
| `pretrained` | True | Start from COCO pretrained weights |
| `num_workers` | 4 | Dataloader workers |

Training outputs `best.pt` (model weights), a per-epoch CSV log, and a JSON summary with final metrics.

### Inference

Runs sliding-window inference over full-size raster images.

| Parameter              | Default | What it does                              |
|-------------------|------------------|-----------------------------------|
| `tile_size`            | 512     | Sliding window size in pixels             |
| `overlap`              | 0.1     | Overlap between adjacent tiles (0–0.5)    |
| `confidence_threshold` | 0.5     | Minimum confidence to keep a detection    |
| `nms_iou_threshold`    | 0.3     | IoU threshold for non-maximum suppression |
| `batch_size`           | 8       | Batch size for GPU inference              |

Predictions are automatically converted from tile-relative pixel coordinates to full-image geo-coordinates, merged across overlapping tiles, and filtered with per-class NMS.

### Export and Visualization

Choose one or more output formats:

- **GeoJSON** — polygons with class labels, confidence scores, geographic coordinates, and (after MA classification) one `attr_<name>` probability column per attribute
- **CSV** — tabular format with bounding box coordinates
- **PNG** — high-level visualization overlay on the original raster image

### Multi-Attribute Classification

The MAC stage gives label(s) for detected feature (default: ResNet-50, ImageNet pretrained).

ODEON allows two possible ways to provide multi-attribute annotations:

1.  **Attribute columns in your labels GeoJSON**
2.  **The annotation template** — if your data has no attributes, the Train-MA workflow exports `ma_annotations.csv` (one row per labeled feature with full metadata: class, source image, geo coordinates, crop thumbnail path) plus a folder of crop thumbnails. Fill the attribute cells in Excel or GIS software (`1/0`; blank = unknown), then re-run the workflow and import the CSV.

## Supported Models

As of 0.3, ODEON supports the following models. For Faster R-CNN, specifically, we also allow replacement with pretrained weights. This helps leverage other large-scale training and foundation models.

### YOLO11

| Variant   | Size             | Default image size |
|-----------|------------------|--------------------|
| `yolo11n` | Nano             | 512                |
| `yolo11s` | Small            | 512                |
| `yolo11m` | Medium (default) | 512                |
| `yolo11l` | Large            | 512                |
| `yolo11x` | Extra-large      | 512                |

### RT-DETR

| Variant            | Backbone          | Default image size |
|--------------------|-------------------|--------------------|
| `rtdetr-l`         | Default (default) | 640                |
| `rtdetr-x`         | Default           | 640                |
| `rtdetr-resnet50`  | ResNet-50         | 640                |
| `rtdetr-resnet101` | ResNet-101        | 640                |

### Faster R-CNN

| Variant | Backbone | Default image size |
|------------------------|------------------------|------------------------|
| `fasterrcnn_resnet50_fpn` | ResNet-50 FPN (default) | 512 |
| `fasterrcnn_resnet50_fpn_v2` | ResNet-50 FPN v2 | 512 |
| `fasterrcnn_mobilenet_v3_large_fpn` | MobileNetV3-L FPN | 512 |
| `fasterrcnn_mobilenet_v3_large_320_fpn` | MobileNetV3-L FPN (320) | 512 |

### SSD

| Variant | Backbone | Default image size |
|----|----|----|
| `ssd300_vgg16` | VGG-16 (default) | 512 |
| `ssdlite320_mobilenet_v3_large` | MobileNetV3-L (lightweight) | 512 |

### MA Classifier

| Backbone        | Notes                      |
|-----------------|----------------------------|
| `resnet50`      | Default                    |
| `resnet18`      | Lightweight, fast on CPU   |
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

As in most ML projects, we recommend using GPU. ODEON will auto-detect CUDA availability and fall back to CPU.
