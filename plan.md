# ODEON — Development Plan

> Archaeological feature detection from historical satellite imagery (CORONA / HEXAGON).
> Bottom-up build order. PyTorch + GPU throughout. YOLO first, extensible to other models.

---

## Existing code

| File | Status | Contents |
|---|---|---|
| `config.py` | **Done** | `ProjConfig`, `ClassDef`, `ImageMeta`, `ChipConfig`, `NegConfig`, `AugmentationConfig`, `BalanceConfig`, `SplitConfig`, `TrainConfig`, `InferenceConfig`, `PredictionResult` |
| `utils/device.py` | **Done** | `get_device()`, `is_gpu_device()` |
| `main.py` | Stub | CLI entry point |

---

## Phase 1 — I/O & Utilities

### 1.1 `io/__init__.py`
Empty init.

### 1.2 `io/raster.py` — Raster I/O

Handles all GeoTIFF reading. Supports 1-band grayscale and multi-band RGB.

| Function | Signature | Purpose |
|---|---|---|
| `read_image_meta` | `(path: Path) -> ImageMeta` | Open a `.tif` with `rasterio`, populate `ImageMeta` (width, height, bands, dtype, crs, nodata, bounds). |
| `read_all_images` | `(input_dir: Path) -> list[ImageMeta]` | Glob `input_dir/*.tif`, call `read_image_meta` on each. Raise if none found. |
| `read_window_pixels` | `(meta: ImageMeta, window: rasterio.windows.Window) -> np.ndarray` | Read a pixel window from the raster, return `(H, W)` or `(H, W, C)` array. Convert to `uint8` if needed. |
| `read_geo_window` | `(meta: ImageMeta, bounds: tuple[float,float,float,float]) -> tuple[np.ndarray, Affine]` | Given geographic bounds `(minx, miny, maxx, maxy)`, compute the pixel `Window`, call `read_window_pixels`, return the array and the sub-window `Affine` transform. |
| `get_pixel_size` | `(meta: ImageMeta) -> tuple[float, float]` | Return `(res_x, res_y)` in CRS units from the raster's transform. |

**Key details:**
- All rasters are opened with `rasterio.open()` in read mode; the handle is opened/closed per call (no persistent handle).
- `nodata` pixels are identified from `meta.nodata_value`; they are preserved as-is in the returned array.
- Grayscale images return shape `(H, W)`; RGB returns `(H, W, 3)`.

### 1.3 `io/vector.py` — Vector I/O

Handles GeoJSON training labels and the `classes.txt` definition file.

| Function | Signature | Purpose |
|---|---|---|
| `read_geojson` | `(path: Path) -> gpd.GeoDataFrame` | Read a GeoJSON file with `geopandas`. |
| `parse_classes_file` | `(path: Path) -> list[ClassDef]` | Parse `classes.txt` (format: `0 Fort\n1 Canal\n...`). Return list of `ClassDef`. |
| `reproject_to_crs` | `(gdf: gpd.GeoDataFrame, target_epsg: int) -> gpd.GeoDataFrame` | Reproject vector data to match a raster's CRS. |
| `filter_by_bounds` | `(gdf: gpd.GeoDataFrame, bounds: tuple) -> gpd.GeoDataFrame` | Spatial filter: keep only features intersecting the given bounding box. |
| `polygons_to_bboxes` | `(gdf: gpd.GeoDataFrame) -> list[tuple[int, float, float, float, float]]` | Convert each polygon geometry to `(class_id, minx, miny, maxx, maxy)`. |

### 1.4 `utils/__init__.py`
Empty init.

### 1.5 `utils/geo.py` — Geospatial Utilities

Coordinate conversion and CRS helpers.

| Function | Signature | Purpose |
|---|---|---|
| `geo_to_pixel` | `(x: float, y: float, transform: Affine) -> tuple[int, int]` | Convert geographic coordinate to pixel `(col, row)` using rasterio's `~transform`. |
| `pixel_to_geo` | `(col: int, row: int, transform: Affine) -> tuple[float, float]` | Convert pixel `(col, row)` to geographic `(x, y)`. |
| `geo_bounds_to_pixel_window` | `(bounds: tuple, transform: Affine) -> rasterio.windows.Window` | Convert `(minx, miny, maxx, maxy)` to a pixel `Window`. |
| `pixel_window_to_geo_bounds` | `(window: rasterio.windows.Window, transform: Affine) -> tuple` | Inverse of above. |
| `check_crs_match` | `(epsg_a: int, epsg_b: int) -> bool` | Simple equality check on EPSG codes. |
| `compute_overlap_bounds` | `(bounds_a: tuple, bounds_b: tuple) -> Optional[tuple]` | Return intersection bounds or `None` if no overlap. |

---

## Phase 2 — Tiling

### 2.1 `tiling/__init__.py`
Empty init.

### 2.2 `tiling/checks.py` — Chip Validation

| Function | Signature | Purpose |
|---|---|---|
| `compute_nodata_fraction` | `(chip_array: np.ndarray, nodata_value: float) -> float` | Fraction of pixels equal to `nodata_value`. |
| `is_chip_valid` | `(chip_array: np.ndarray, nodata_value: float, max_fraction: float) -> bool` | Return `True` if `compute_nodata_fraction < max_fraction`. |
| `find_best_image_for_chip` | `(chip_bounds: tuple, images: list[ImageMeta]) -> Optional[ImageMeta]` | Among all loaded images, find the one where the chip region has the lowest nodata fraction. Return `None` if all exceed threshold. This handles the case where a polygon falls in nodata of one image but is preserved in another. |

### 2.3 `tiling/chip.py` — Shared Chip Generation

The core chipping function used by **both** positive and negative tile creation.

| Function | Signature | Purpose |
|---|---|---|
| `generate_chip` | `(center_geo: tuple[float,float], chip_size_px: int, pixel_size: tuple[float,float], images: list[ImageMeta], nodata_max_fraction: float, offset_px: int = 0, rng: np.random.Generator = None) -> Optional[tuple[np.ndarray, Affine, ImageMeta]]` | Given a geographic center, apply random offset (up to `offset_px` pixels in x/y), compute chip bounds, call `find_best_image_for_chip`, read the window. Returns `(pixels, transform, source_image)` or `None` if no valid image. |
| `save_chip` | `(chip_array: np.ndarray, chip_transform: Affine, crs_epsg: int, out_path: Path) -> None` | Write a chip to GeoTIFF using `rasterio`. |

### 2.4 `tiling/positive.py` — Positive Tile Extraction

| Function | Signature | Purpose |
|---|---|---|
| `extract_positive_chips` | `(labels_gdf: gpd.GeoDataFrame, classes: list[ClassDef], images: list[ImageMeta], chip_cfg: ChipConfig, output_dir: Path) -> list[ChipConfig]` | For each labeled feature: compute centroid, call `generate_chip` with random offset, clip label polygons to chip bounds, compute label bboxes relative to chip, save chip + metadata. Returns list of `ChipConfig` for all successfully created positive chips. |
| `clip_labels_to_chip` | `(labels_gdf: gpd.GeoDataFrame, chip_bounds: tuple) -> gpd.GeoDataFrame` | Clip/intersect label geometries with chip extent. |
| `labels_to_chip_bboxes` | `(clipped_gdf: gpd.GeoDataFrame, chip_transform: Affine, chip_size: int) -> list[tuple[int, float, float, float, float]]` | Convert clipped geo-polygons to normalized `(class_id, x_center, y_center, w, h)` bounding boxes in pixel-fraction coords (YOLO format). |

### 2.5 `tiling/negative.py` — Negative Tile Sampling

| Function | Signature | Purpose |
|---|---|---|
| `sample_negative_centers` | `(images: list[ImageMeta], positive_centers: list[tuple], neg_cfg: NegConfig, chip_size_px: int, pixel_size: tuple, rng: np.random.Generator) -> list[tuple[float, float]]` | Random-sample geographic points that are at least `min_distance_chip_size * chip_size` away from any positive center. Samples within the union of all image bounds. |
| `load_hard_negatives` | `(path: Path) -> list[tuple[float, float]]` | Read optional GeoJSON/shapefile of user-specified hard-negative locations. Return centroids. |
| `extract_negative_chips` | `(neg_centers: list[tuple], images: list[ImageMeta], chip_cfg: ChipConfig, output_dir: Path) -> list[ChipConfig]` | For each negative center, call `generate_chip`, save chip with `is_positive=False` and empty labels. |
| `generate_additional_negatives` | `(hard_neg_centers: list[tuple], total_needed: int, images: list[ImageMeta], chip_cfg: ChipConfig, pixel_size: tuple, rng: np.random.Generator) -> list[tuple[float, float]]` | If user provides fewer hard-negative coordinates than `neg_count`, fill remaining count by sampling around the hard-negative locations (within a buffer). |

---

## Phase 3 — Data Preparation & Training (YOLO)

### 3.1 `data/__init__.py`
Empty init.

### 3.2 `data/prepare.py` — Format for Model

| Function | Signature | Purpose |
|---|---|---|
| `format_for_yolo` | `(chip_configs: list[ChipConfig], output_dir: Path) -> None` | For each chip: copy image to `images/` folder, write YOLO `.txt` label file (one line per bbox: `class_id x_center y_center w h`). Negative chips get an empty `.txt`. |
| `split_dataset` | `(chip_configs: list[ChipConfig], split_cfg: SplitConfig) -> dict[str, list[ChipConfig]]` | Stratified split into `{"train": [...], "val": [...], "test": [...]}`. Uses `sklearn.model_selection.train_test_split` with stratification by class presence. |
| `organize_yolo_dirs` | `(splits: dict, prepared_dir: Path) -> Path` | Create YOLO directory structure: `prepared_dir/{train,val,test}/{images,labels}/`. Symlink or copy files. Return `prepared_dir`. |
| `write_data_yaml` | `(prepared_dir: Path, classes: list[ClassDef], train_path: Path, val_path: Path) -> Path` | Write `data.yaml` for Ultralytics: `path`, `train`, `val`, `nc`, `names`. Return path to yaml. |

### 3.3 `data/augment.py` — Augmentation

| Function | Signature | Purpose |
|---|---|---|
| `build_augmentation_pipeline` | `(aug_cfg: AugmentationConfig) -> A.Compose` | Build an `albumentations.Compose` pipeline with bbox-aware transforms (flips, rotation, brightness, contrast, noise). Returns the composed transform. |
| `augment_chip` | `(image: np.ndarray, bboxes: list, class_ids: list, pipeline: A.Compose) -> tuple[np.ndarray, list, list]` | Apply augmentation to a single chip + its bboxes. Return transformed `(image, bboxes, class_ids)`. |
| `augment_dataset` | `(chip_dir: Path, label_dir: Path, aug_cfg: AugmentationConfig, num_augmented_per_chip: int) -> int` | Iterate over chips, apply augmentations, save augmented copies. Return total augmented count. |

**Note:** Uses `albumentations` for bbox-safe augmentations (handles bbox clipping/removal automatically).

### 3.4 `data/balance.py` — Class Balancing

| Function | Signature | Purpose |
|---|---|---|
| `compute_class_distribution` | `(chip_configs: list[ChipConfig]) -> dict[int, int]` | Count chips per class (including negative=background class). |
| `undersample_negatives` | `(chip_configs: list[ChipConfig], ratio: float) -> list[ChipConfig]` | Keep only `ratio * num_positive` negative chips. `ratio=1.0` means equal pos/neg. |
| `compute_class_weights` | `(distribution: dict[int, int]) -> dict[int, float]` | Inverse-frequency weights for focal loss or weighted sampling. |
| `build_weighted_sampler` | `(chip_configs: list[ChipConfig], class_weights: dict[int, float]) -> torch.utils.data.WeightedRandomSampler` | Create a PyTorch weighted sampler so that minority classes are oversampled during training. |
| `get_focal_loss_params` | `(distribution: dict[int, int]) -> dict` | Compute alpha values per class for focal loss, based on class frequencies. |

### 3.5 `data/dataset.py` — PyTorch Dataset

| Dataclass / Class | Purpose |
|---|---|
| `YOLOChipDataset(torch.utils.data.Dataset)` | Loads chip images + YOLO label files. Applies optional augmentations. Returns `(image_tensor, targets)` where `image_tensor` is `(C, H, W)` float32 and `targets` is a list of `(class_id, x, y, w, h)`. |

| Method | Signature | Purpose |
|---|---|---|
| `__init__` | `(self, image_dir: Path, label_dir: Path, transform: Optional[A.Compose], img_size: int)` | Store paths, load file lists, set transform. |
| `__len__` | `(self) -> int` | Number of chips. |
| `__getitem__` | `(self, idx: int) -> tuple[Tensor, Tensor]` | Read image, read label, apply transform, normalize to `[0,1]`, convert grayscale→3-channel if needed, return tensors. |
| `create_yolo_dataset` | *standalone function* `(prepared_dir: Path, split: str, aug_cfg: Optional[AugmentationConfig], img_size: int) -> YOLOChipDataset` | Factory: build dataset for a given split ("train"/"val"/"test"). |

**Grayscale handling:** If input is 1-band, replicate to 3 channels (`np.stack([gray, gray, gray])`) since YOLO expects 3-channel input.

### 3.6 `models/__init__.py`
Empty init.

### 3.7 `models/yolo.py` — YOLO Model Wrapper

Thin wrapper around `ultralytics.YOLO`.

| Function | Signature | Purpose |
|---|---|---|
| `load_yolo_model` | `(variant: str, pretrained: bool = True) -> YOLO` | Load an Ultralytics YOLO model by variant string (e.g., `"yolo11m"`, `"yolov8n"`). If `pretrained=True`, downloads COCO weights. |
| `get_available_variants` | `() -> list[str]` | Return list of supported YOLO variants. |

**Note:** The `ultralytics` library handles the model architecture, training loop, loss function (including focal loss), and inference internally. Our wrapper keeps this layer thin.

### 3.8 `models/base.py` — Abstract Model Interface (Future-proofing)

| Class | Purpose |
|---|---|
| `BaseDetector(ABC)` | Abstract base class for all detection models. Defines the interface that YOLO and future models (Faster R-CNN, etc.) must implement. |

| Abstract Method | Signature | Purpose |
|---|---|---|
| `train` | `(self, data_path: Path, train_cfg: TrainConfig, device: torch.device) -> Path` | Train the model, return path to best weights. |
| `predict` | `(self, image: Tensor, conf: float, iou: float) -> list[PredictionResult]` | Run inference on a single image tensor. |
| `load_weights` | `(self, weights_path: Path) -> None` | Load saved weights. |

### 3.9 `train/__init__.py`
Empty init.

### 3.10 `train/trainer.py` — Training Orchestration

| Function | Signature | Purpose |
|---|---|---|
| `train_yolo` | `(model: YOLO, data_yaml: Path, train_cfg: TrainConfig, proj_cfg: ProjConfig, device: torch.device) -> Path` | Call `model.train(data=data_yaml, epochs=..., batch=..., imgsz=..., device=..., project=..., patience=..., lr0=..., optimizer=..., ...)`. Returns path to `best.pt`. |
| `setup_callbacks` | `(logs_dir: Path) -> dict` | Register Ultralytics callbacks for logging per-epoch metrics (mAP, loss) to a CSV in `logs_dir`. |
| `log_epoch_metrics` | `(metrics: dict, epoch: int, log_path: Path) -> None` | Append one row to `training_log.csv` with epoch, box_loss, cls_loss, mAP50, mAP50-95, etc. |
| `save_training_summary` | `(results, proj_cfg: ProjConfig) -> None` | After training completes, save a summary JSON with best mAP, total epochs, time elapsed, config used. |

---

## Phase 4 — Inference & Export

### 4.1 `inference/__init__.py`
Empty init.

### 4.2 `inference/predict.py` — Sliding-Window Inference

| Function | Signature | Purpose |
|---|---|---|
| `generate_tile_grid` | `(image_meta: ImageMeta, tile_size: int, overlap: float) -> list[rasterio.windows.Window]` | Compute a grid of overlapping tile windows covering the entire image. |
| `predict_tiles` | `(model: YOLO, image_meta: ImageMeta, inf_cfg: InferenceConfig, device: torch.device, progress_callback: Optional[Callable] = None) -> list[tuple[PredictionResult, Window]]` | Slide over image in tiles, batch-predict with YOLO, collect raw detections with their source windows. Calls `progress_callback(current_tile, total_tiles)` for progress display. Uses GPU batching: loads `batch_size` tiles into a tensor batch → runs model → collects results. |
| `prepare_tile_batch` | `(image_meta: ImageMeta, windows: list[Window]) -> Tensor` | Read multiple tile windows, normalize, stack into a `(B, 3, H, W)` tensor on GPU. Handles grayscale→3ch conversion. |

### 4.3 `inference/postprocess.py` — NMS & Merge

| Function | Signature | Purpose |
|---|---|---|
| `merge_tile_predictions` | `(tile_preds: list[tuple[PredictionResult, Window]], image_meta: ImageMeta) -> list[PredictionResult]` | Convert per-tile pixel bboxes to full-image geo-coordinates. |
| `apply_nms` | `(predictions: list[PredictionResult], iou_threshold: float) -> list[PredictionResult]` | Apply non-maximum suppression across all merged predictions using `torchvision.ops.nms` on GPU. |
| `filter_by_confidence` | `(predictions: list[PredictionResult], threshold: float) -> list[PredictionResult]` | Drop predictions below confidence threshold. |

### 4.4 `inference/georef.py` — Geo-Referencing Predictions

| Function | Signature | Purpose |
|---|---|---|
| `predictions_to_geodataframe` | `(predictions: list[PredictionResult], crs_epsg: int) -> gpd.GeoDataFrame` | Convert `PredictionResult` list to a GeoDataFrame with `Polygon` geometries (from bboxes), class columns, and confidence. |
| `bbox_to_polygon` | `(bbox: tuple[float,float,float,float]) -> shapely.geometry.Polygon` | Convert `(minx, miny, maxx, maxy)` to a Shapely polygon. |

### 4.5 `io/export.py` — Save Results

| Function | Signature | Purpose |
|---|---|---|
| `export_geojson` | `(gdf: gpd.GeoDataFrame, path: Path) -> None` | Write GeoDataFrame to `.geojson`. |
| `export_csv` | `(predictions: list[PredictionResult], path: Path) -> None` | Write predictions to CSV with columns: `class_id, class_name, confidence, minx, miny, maxx, maxy`. |
| `export_predictions` | `(predictions: list[PredictionResult], crs_epsg: int, pred_dir: Path, project_name: str) -> tuple[Path, Path]` | Orchestrator: calls `predictions_to_geodataframe`, `export_geojson`, `export_csv`. Returns `(geojson_path, csv_path)`. |

---

## Phase 5 — CLI Wizard (`main.py`)

The entry point that orchestrates the full pipeline via interactive prompts.

### 5.1 `utils/prompts.py` — User Input Helpers

| Function | Signature | Purpose |
|---|---|---|
| `prompt_str` | `(msg: str, default: str = None) -> str` | Prompt user for a string. |
| `prompt_int` | `(msg: str, default: int = None, min_val: int = None, max_val: int = None) -> int` | Prompt for integer with validation. |
| `prompt_float` | `(msg: str, default: float = None, min_val: float = None, max_val: float = None) -> float` | Prompt for float with validation. |
| `prompt_path` | `(msg: str, must_exist: bool = False) -> Path` | Prompt for a filesystem path. |
| `prompt_choice` | `(msg: str, options: list[str]) -> str` | Prompt user to pick from a list. |
| `prompt_yes_no` | `(msg: str, default: bool = True) -> bool` | Y/N prompt. |
| `wait_for_files` | `(directory: Path, pattern: str, msg: str) -> list[Path]` | Print message, wait for user to press Enter, then glob for files. Raise if none found. |

### 5.2 `main.py` — CLI Workflow

The `main()` function drives the 10-step pipeline:

```
def main():
    # ─── Step 1: Project setup ───
    #   prompt_str("Project name")
    #   prompt_path("Output directory")
    #   -> create ProjConfig, make all directories

    # ─── Step 2: Image input ───
    #   create input_dir, prompt user to place .tif files
    #   wait_for_files(input_dir, "*.tif")
    #   -> read_all_images() -> list[ImageMeta]

    # ─── Step 3: Training data ───
    #   create training_dir, prompt for GeoJSON + classes.txt
    #   wait_for_files(training_dir, "*.geojson")
    #   -> read_geojson(), parse_classes_file() -> GeoDataFrame, list[ClassDef]
    #   -> reproject_to_crs() to match images

    # ─── Step 4: Model selection ───
    #   prompt_choice("Model", ["yolo"])
    #   if yolo: prompt yolo_variant from get_available_variants()
    #   -> store model_type in TrainConfig

    # ─── Step 5: Positive tile extraction ───
    #   prompt_int("chip_size", default=512)
    #   prompt_int("random_offset_max", default=64)
    #   prompt_float("nodata_max_fraction", default=0.1)
    #   -> ChipConfig
    #   -> extract_positive_chips() -> list[ChipConfig]
    #   print summary: N positive chips created

    # ─── Step 6: Negative tile extraction ───
    #   prompt_int("neg_count", default=1000)
    #   prompt_float("min_distance_chip_sizes", default=5.0)
    #   prompt_path("hard_negative_geojson", optional)
    #   -> NegConfig
    #   -> load_hard_negatives() if provided
    #   -> generate_additional_negatives() if needed
    #   -> sample_negative_centers()
    #   -> extract_negative_chips() -> list[ChipConfig]
    #   print summary: N negative chips created

    # ─── Step 7: Data preparation ───
    #   prompt train/val/test ratios -> SplitConfig
    #   prompt augmentation settings -> AugmentationConfig
    #   prompt negative_undersample_ratio -> BalanceConfig
    #   -> split_dataset()
    #   -> undersample_negatives() per split
    #   -> format_for_yolo()
    #   -> organize_yolo_dirs()
    #   -> augment_dataset() on training split
    #   -> compute_class_weights() -> focal loss params
    #   -> write_data_yaml()
    #   -> build_weighted_sampler() (passed to trainer)

    # ─── Step 8: Training ───
    #   prompt epochs, batch_size, lr, optimizer, patience, iou -> TrainConfig
    #   -> get_device()
    #   -> load_yolo_model()
    #   -> setup_callbacks()
    #   -> train_yolo()
    #     - prints progress each epoch (loss, mAP)
    #     - saves training_log.csv each epoch
    #     - saves best.pt to weights_dir
    #   -> save_training_summary()

    # ─── Step 9: Inference ───
    #   prompt batch_size, tile_size, overlap, confidence, nms_iou -> InferenceConfig
    #   -> load best weights
    #   -> for each image in images:
    #       predict_tiles(progress_callback=print_progress)
    #       merge_tile_predictions()
    #       apply_nms()
    #       filter_by_confidence()
    #       collect all predictions

    # ─── Step 10: Export ───
    #   -> export_predictions() -> geojson + csv in pred_dir
    #   print final summary: N detections, paths to outputs
```

---

## Summary: All Modules, Functions & Classes

### Dataclasses (in `config.py` — already complete)

| Dataclass | Used in Step |
|---|---|
| `ProjConfig` | 1 |
| `ClassDef` | 3 |
| `ImageMeta` | 2 |
| `ChipConfig` | 5, 6 |
| `NegConfig` | 6 |
| `AugmentationConfig` | 7 |
| `BalanceConfig` | 7 |
| `SplitConfig` | 7 |
| `TrainConfig` | 4, 8 |
| `InferenceConfig` | 9 |
| `PredictionResult` | 9, 10 |

### Classes to create

| Class | File | Purpose |
|---|---|---|
| `YOLOChipDataset` | `data/dataset.py` | PyTorch Dataset for YOLO chips |
| `BaseDetector` | `models/base.py` | Abstract model interface |

### All functions to implement (32 total)

| # | Module | Function | Step |
|---|---|---|---|
| 1 | `io/raster.py` | `read_image_meta` | 2 |
| 2 | `io/raster.py` | `read_all_images` | 2 |
| 3 | `io/raster.py` | `read_window_pixels` | 5, 6, 9 |
| 4 | `io/raster.py` | `read_geo_window` | 5, 6, 9 |
| 5 | `io/raster.py` | `get_pixel_size` | 5, 6 |
| 6 | `io/vector.py` | `read_geojson` | 3 |
| 7 | `io/vector.py` | `parse_classes_file` | 3 |
| 8 | `io/vector.py` | `reproject_to_crs` | 3 |
| 9 | `io/vector.py` | `filter_by_bounds` | 5 |
| 10 | `io/vector.py` | `polygons_to_bboxes` | 5 |
| 11 | `utils/geo.py` | `geo_to_pixel` | 5, 6, 9 |
| 12 | `utils/geo.py` | `pixel_to_geo` | 5, 6, 9 |
| 13 | `utils/geo.py` | `geo_bounds_to_pixel_window` | 5, 6, 9 |
| 14 | `utils/geo.py` | `pixel_window_to_geo_bounds` | 9 |
| 15 | `utils/geo.py` | `check_crs_match` | 3 |
| 16 | `utils/geo.py` | `compute_overlap_bounds` | 5, 6 |
| 17 | `tiling/checks.py` | `compute_nodata_fraction` | 5, 6 |
| 18 | `tiling/checks.py` | `is_chip_valid` | 5, 6 |
| 19 | `tiling/checks.py` | `find_best_image_for_chip` | 5, 6 |
| 20 | `tiling/chip.py` | `generate_chip` | 5, 6 |
| 21 | `tiling/chip.py` | `save_chip` | 5, 6 |
| 22 | `tiling/positive.py` | `extract_positive_chips` | 5 |
| 23 | `tiling/positive.py` | `clip_labels_to_chip` | 5 |
| 24 | `tiling/positive.py` | `labels_to_chip_bboxes` | 5 |
| 25 | `tiling/negative.py` | `sample_negative_centers` | 6 |
| 26 | `tiling/negative.py` | `load_hard_negatives` | 6 |
| 27 | `tiling/negative.py` | `extract_negative_chips` | 6 |
| 28 | `tiling/negative.py` | `generate_additional_negatives` | 6 |
| 29 | `data/prepare.py` | `format_for_yolo` | 7 |
| 30 | `data/prepare.py` | `split_dataset` | 7 |
| 31 | `data/prepare.py` | `organize_yolo_dirs` | 7 |
| 32 | `data/prepare.py` | `write_data_yaml` | 7 |
| 33 | `data/augment.py` | `build_augmentation_pipeline` | 7 |
| 34 | `data/augment.py` | `augment_chip` | 7 |
| 35 | `data/augment.py` | `augment_dataset` | 7 |
| 36 | `data/balance.py` | `compute_class_distribution` | 7 |
| 37 | `data/balance.py` | `undersample_negatives` | 7 |
| 38 | `data/balance.py` | `compute_class_weights` | 7 |
| 39 | `data/balance.py` | `build_weighted_sampler` | 7 |
| 40 | `data/balance.py` | `get_focal_loss_params` | 7 |
| 41 | `data/dataset.py` | `create_yolo_dataset` | 7 |
| 42 | `models/yolo.py` | `load_yolo_model` | 8 |
| 43 | `models/yolo.py` | `get_available_variants` | 4 |
| 44 | `train/trainer.py` | `train_yolo` | 8 |
| 45 | `train/trainer.py` | `setup_callbacks` | 8 |
| 46 | `train/trainer.py` | `log_epoch_metrics` | 8 |
| 47 | `train/trainer.py` | `save_training_summary` | 8 |
| 48 | `inference/predict.py` | `generate_tile_grid` | 9 |
| 49 | `inference/predict.py` | `predict_tiles` | 9 |
| 50 | `inference/predict.py` | `prepare_tile_batch` | 9 |
| 51 | `inference/postprocess.py` | `merge_tile_predictions` | 9 |
| 52 | `inference/postprocess.py` | `apply_nms` | 9 |
| 53 | `inference/postprocess.py` | `filter_by_confidence` | 9 |
| 54 | `inference/georef.py` | `predictions_to_geodataframe` | 10 |
| 55 | `inference/georef.py` | `bbox_to_polygon` | 10 |
| 56 | `io/export.py` | `export_geojson` | 10 |
| 57 | `io/export.py` | `export_csv` | 10 |
| 58 | `io/export.py` | `export_predictions` | 10 |
| 59 | `utils/prompts.py` | `prompt_str` | 1–9 |
| 60 | `utils/prompts.py` | `prompt_int` | 1–9 |
| 61 | `utils/prompts.py` | `prompt_float` | 1–9 |
| 62 | `utils/prompts.py` | `prompt_path` | 1–9 |
| 63 | `utils/prompts.py` | `prompt_choice` | 4 |
| 64 | `utils/prompts.py` | `prompt_yes_no` | 6 |
| 65 | `utils/prompts.py` | `wait_for_files` | 2, 3 |
| 66 | `main.py` | `main` | all |

---

## Build Order (bottom-up)

The order to implement and test, one file at a time:

```
Phase 1 — I/O (no dependencies beyond config.py)
  1. utils/geo.py
  2. io/raster.py          (depends on: utils/geo)
  3. io/vector.py           (depends on: utils/geo, config)
  4. utils/prompts.py       (standalone)

Phase 2 — Tiling (depends on Phase 1)
  5. tiling/checks.py       (depends on: io/raster)
  6. tiling/chip.py          (depends on: tiling/checks, io/raster, utils/geo)
  7. tiling/positive.py     (depends on: tiling/chip, io/vector)
  8. tiling/negative.py     (depends on: tiling/chip, io/vector)

Phase 3 — Data + Training (depends on Phase 2)
  9. data/prepare.py        (depends on: tiling/positive, tiling/negative)
  10. data/augment.py       (depends on: albumentations)
  11. data/balance.py       (depends on: torch, config)
  12. data/dataset.py       (depends on: data/augment, torch)
  13. models/base.py        (standalone ABC)
  14. models/yolo.py        (depends on: ultralytics)
  15. train/trainer.py      (depends on: models/yolo, data/dataset)

Phase 4 — Inference (depends on Phase 3)
  16. inference/predict.py   (depends on: io/raster, models/yolo, utils/geo)
  17. inference/postprocess.py (depends on: torchvision.ops.nms)
  18. inference/georef.py    (depends on: geopandas, shapely)
  19. io/export.py           (depends on: inference/georef)

Phase 5 — Integration
  20. main.py               (depends on: everything above)
```

---

## Dependencies (additions to `requirements.txt`)

```
# Core
python>=3.10
torch>=2.1.0
torchvision>=0.16

# Geospatial
rasterio>=1.3
geopandas>=0.14
shapely>=2.0
fiona>=1.9
pyproj>=3.6

# Detection
ultralytics>=8.1

# Data
albumentations>=1.3
scikit-learn>=1.3
numpy>=1.24
pandas>=2.0

# Utilities
tqdm>=4.66
pyyaml>=6.0
```

---

## Key Design Decisions

1. **Shared `generate_chip()`** — Both positive and negative extraction use the same core function in `tiling/chip.py`, preventing code duplication.

2. **Multi-image nodata handling** — `find_best_image_for_chip()` checks the same geographic region across all loaded images and picks the one with the least nodata. This is critical for CORONA/HEXAGON strips that have irregular borders.

3. **YOLO via Ultralytics** — The training loop is delegated to `ultralytics` (which handles loss computation, mAP calculation, LR scheduling internally). Our `train/trainer.py` is a thin orchestrator that sets parameters and captures metrics.

4. **GPU batching in inference** — `predict_tiles()` batches tiles into tensors on GPU rather than predicting one-by-one, maximizing throughput.

5. **`BaseDetector` ABC** — Even though only YOLO is implemented now, the abstract interface makes adding Faster R-CNN / Mask R-CNN / U-Net straightforward later.

6. **Imbalanced data strategy** — Three complementary approaches:
   - **Undersampling negatives** (`BalanceConfig.negative_undersample_ratio`)
   - **Weighted sampling** (`build_weighted_sampler` for PyTorch DataLoader)
   - **Focal loss** (`get_focal_loss_params` — Ultralytics YOLO supports focal loss natively via `fl_gamma` parameter)

7. **Grayscale→3ch** — Handled at the dataset level by replicating the single channel, so all downstream model code works with standard 3-channel input.
