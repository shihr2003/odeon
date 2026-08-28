"""
Project configuration dataclasses
Casey Shi
"""

from dataclasses import dataclass, field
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
    weight: float = 1.0                 # inverse-frequency weight, populated by balance

@dataclass
class ImageMeta:
    """Dataclass for ortho historical images."""
    path: Path
    width: int
    height: int
    bands: int
    dtype: str
    crs_epsg: int = field(default=4326, kw_only=True)
    nodata_value: Optional[float]
    bounds: Tuple[float, float, float, float]

@dataclass
class ChipConfig:
    """User settings for chip extraction."""
    chip_size: int                      # in pixels
    rand_offset_max: int = 128          # in pixels
    nodata_max_fraction: float = 0.25   # reject chip if >n% nodata
    random_seed: int = 42               # reproducibility seed for chip offsets & negative sampling
    save_polygons: bool = False         # also capture irregular polygon outlines (segmentation), not just bboxes

@dataclass
class Chip:
    """Base class for a single extracted chip."""
    chip_id: str
    chip_path: Path                     # path to saved GeoTIFF
    center_geo: Tuple[float, float]     # geographic center (x, y)
    chip_size: float                    # chip_size in pixels
    crs_epsg: int = field(default=4326, kw_only=True)
    data_split: str = field(default='train', kw_only=True)      # which dataset this chip belongs to
    bounds: Optional[Tuple[float, float, float, float]] = field(default=None, kw_only=True)  # geo (minx, miny, maxx, maxy)
    source_image: Path                  # which raster it came from

@dataclass
class PosChip(Chip):
    """A chip centered on a labeled archaeological feature."""
    label_polygons: List                # shapely geometries (always populated)
    label_bboxes: List[Tuple[int, float, float, float, float]]  # (class_id, x, y, w, h)
    class_ids: List[int]                # which classes are present in this chip
    # source-feature row index (in the labels GeoJSON) per bbox, aligned with label_bboxes;
    # links each box to its feature attributes for the multi-attribute (MA) stage
    label_feature_ids: List[int] = field(default_factory=list, kw_only=True)
    # normalized polygon rings (segmentation): one flat [x1, y1, ..., xn, yn] in
    # pixel-fraction coords per bbox, index-aligned with label_bboxes. Empty unless
    # ChipConfig.save_polygons was set — the bbox stays the canonical geometry.
    label_polygons_norm: List = field(default_factory=list, kw_only=True)

@dataclass
class NegChip(Chip):
    """A background chip with no archaeological features."""
    distance_to_nearest_pos_px: float      # in pixels
    is_hard_negative: bool = False      # True if from user-specified FP area

@dataclass
class NegSamplingConfig:
    """Settings for negative chip sampling strategy."""
    neg_count: int = 1000
    min_distance_px: float = 1000       # px away from positive examples
    hard_negative_gjson_path: Optional[Path] = None     # optional geojson of FP areas
    # auto generated
    hard_negative_count: int = 0

@dataclass
class AugmentationConfig:
    """Augmentation settings."""
    horizontal_flip: bool = True
    vertical_flip: bool = True
    random_rotate_degrees: float = 0
    random_brightness: float = 0.2
    random_contrast: float = 0.2
    gaussian_noise_std: float = 0.02
    n_augmentations: int = 2                        # number of augmented copies per chip
    random_seed: int = 42                            # reproducibility seed for augmentation
    custom_transforms: Optional[list] = None        # list of torchvision transforms

@dataclass
class BalanceConfig:
    """Balance settings for highly imbalanced archaeological datasets."""
    weighted_loss: bool = True              # for multi-class detection; under development
    oversample_ratio: float = 1             # 1 = no oversampling
    undersample_ratio: float = 1            # 1 = no undersampling
    auto_ratio: bool = True                 # automatically determines an over/undersample ratio
    fl_gamma: float = 0
    # to do: SMOTE??

@dataclass
class SplitConfig:
    """Split settings."""
    # user defined
    train_ratio: float = 0.7
    val_ratio: float = 0.2
    stratify_by_class: bool = True                  # important for archaeological app
    random_seed: int = 42
    # auto generated
    test_ratio: float = 0.1

    def __post_init__(self):
        self.test_ratio = 1.0 - self.train_ratio - self.val_ratio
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
    random_seed: int = 42
    # warm-start: load model weights from this checkpoint (.pt), then train with a
    # fresh optimizer/epoch counter. Useful for continuing a failed/interrupted run.
    resume_checkpoint: str = ""
    # YOLO specifics
    yolo_variant: str = "yolo11m"
    yolo_img_size: int = 512
    pretrained: bool = True
    # RT-DETR specifics
    rtdetr_variant: str = "rtdetr-l"
    rtdetr_img_size: int = 640
    # F-R-CNN specifics
    frcnn_variant: str = "fasterrcnn_resnet50_fpn"
    frcnn_img_size: int = 512
    frcnn_backbone_weights: str = ""    # optional custom backbone checkpoint (e.g. RSP/Satlas/CORONA-SSL)
    # SSD specifics
    ssd_variant: str = "ssd300_vgg16"
    ssd_img_size: int = 512
    n_log_samples: int = 8 # How many chips to draw in the train_batch mosaics
    # to do: add a lr scheduler, grad_clipping, other models

@dataclass
class InferenceConfig:
    batch_size: int
    tile_size: int
    overlap: float                # overlap between adjacent tiles
    confidence_threshold: float = 0.5
    nms_iou_threshold: float = 0.3
    # to do: add merge_method like soft-nms

@dataclass
class MATrainConfig:
    """Training settings for the multi-attribute (MA) classifier stage."""
    backbone: str = "resnet50"          # see models/ma_classifier.py for variants
    img_size: int = 224                 # crop resize fed to the classifier
    crop_margin: float = 0.5            # context added around each feature bbox (fraction of bbox size per side)
    use_augmented_chips: bool = True    # also crop from offline-augmented train chips
    flip_augment: bool = True           # light on-the-fly flips during training
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 0.0001
    weight_decay: float = 0.0
    optimizer: str = "AdamW"
    patience: int = 10
    num_workers: int = 4
    pretrained: bool = True             # start from ImageNet weights
    random_seed: int = 42
    # warm-start: load classifier weights from this checkpoint (.pt); fresh optimizer/epoch
    resume_checkpoint: str = ""

@dataclass
class MAInferenceConfig:
    """Inference settings for the multi-attribute (MA) classifier stage."""
    batch_size: int = 32
    decision_threshold: float = 0.5     # probability above which an attribute counts as present

@dataclass
class PredictionResult:
    """Single detection result with geo-coordinates."""
    pred_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox_geo: Tuple[float, float, float, float]    # for object-detection tasks only
    # multi-attribute stage output: {attribute_name: probability}, None until classified
    attributes: Optional[dict] = None