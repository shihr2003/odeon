"""
Project configuration dataclasses
Casey Shi
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, List

@dataclass
class ProjConfig:
    """Root of all paths. Created in step 1."""
    # user defined:
    project_name: str
    output_dir: Path
    # auto generated:
    project_dir: Path               # output_dir/project_name
    input_dir: Path                 # project_dir/"input"
    training_dir: Path              # project_dir/"training_data"
    chips_dir: Path                 # project_dir/"tiles"
    pos_chips_dir: Path             # project_dir/"pos"
    neg_chips_dir: Path             # project_dir/"neg"
    prepared_dir: Path              # project_dir/"prepared"
    weights_dir: Path               # project_dir/"weights"
    logs_dir: Path                  # project_dir/"logs"
    pred_dir: Path              # project_dir/"predictions"
    # to do: add date, username, model_type

@dataclass
class ClassDef:
    """Class definition dataclass."""
    class_id: int
    class_name: str

@dataclass
class ImageMeta:
    """Dataclass for ortho historical images."""
    path: Path
    width: int
    height: int
    bands: int
    dtype: str
    crs_epsg: int
    nodata_value: Optional[float]
    bounds: Tuple[float, float, float, float]

@dataclass
class ChipConfig:
    """Dataclass for each extracted chip."""
    # user defined
    chip_size: int                      # in pixels
    rand_offset_max: int                # in pixels
    nodata_max_fraction: float          # reject chip if >n% nodata
    # auto generated
    chip_id: str
    is_positive: bool
    chip_dir: Path
    crs_epsg: int
    label_polygons: Optional[List]      # shapely geometries
    label_bboxes: Optional[List[Tuple[int, float, float, float, float]]]

@dataclass
class NegConfig:
    """Settings for adding negative chips."""
    # user defined
    neg_count: int = 1000
    min_distance_chip_size: float = 5     # # chip_size away from positive examples
    hard_negative_coords: Optional[Path] = None     # optional geojson of FP areas
    # auto generated
    hard_negative_count: int = 0

@dataclass
class AugmentationConfig:
    """Augmentation settings."""
    horizontal_flip: bool = True
    vertical_flip: bool = True
    random_rotate_degrees: float = 15.0
    random_brightness: float = 0.2
    random_contrast: float = 0.2
    gaussian_noise_std: float = 0.02
    custom_transforms: Optional[list] = None        # list of torchvision transforms

@dataclass
class BalanceConfig:
    """Balance settings for highly imbalanced archaeological datasets."""
    negative_undersample_ratio: float = 1            # 1 = no undersampling
    # to do: add class sampling strategies, class weights, focal loss functions

@dataclass
class SplitConfig:
    """Split settings."""
    # user defined
    train_ratio: float = 0.7
    val_ratio: float = 0.2
    stratify_by_class: bool = True                  # important for archaeological app
    random_seed: int = 42
    # auto generated
    test_ratio: float = 1 - train_ratio - val_ratio

    def __post_init__(self):
        if self.test_ratio < 0:
            raise ValueError('test_ratio must be non-negative: check train & val ratios')

@dataclass
class TrainConfig:
    """Training settings."""
    # user defined
    model_type: str = "yolo"                            # YOLO for now
    epochs: int = 100
    batch_size: int = 16
    learning_rate: float = 0.001
    weight_decay: float = 0.0
    optimizer: str = "adamW"
    patience: int = 10
    iou_threshold: float = 0.5
    dropout: float = 0.0
    num_workers: int = 4
    pin_memory: bool = True
    # YOLO specifics
    yolo_variant: str = "yolo11m"
    yolo_img_size: int = 512
    # to do: add a lr scheduler, grad_clipping, other models

@dataclass
class InferenceConfig:
    batch_size: int
    tile_size: int
    overlap: float                # fraction overlap between adjacent tiles
    confidence_threshold: float = 0.5
    nms_iou_threshold: float = 0.3
    # to do: add merge_method like soft-nms

@dataclass
class PredictionResult:
    """Single detection result with geo-coordinates."""
    class_id: int
    class_name: str
    confidence: float
    bbox_geo: Tuple[float, float, float, float]    # minx, miny, maxx, maxy in CRS