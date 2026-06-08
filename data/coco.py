"""
This script provides functions to convert (post-augmented) YOLO format to COCO format that is suitable for torch.
Used by models such as Faster R-CNN and SSD.

Because we have prepared all datasets so far in ultralytics yolo format, we want to convert them into COCO format for other models.

Author: Casey H. Shi
Date: Jun 8, 2026
"""

import json

import cv2
import torch
from torch.utils.data import Dataset

from config import *
from data.prepare import read_yolo_labels


SPLITS = ("train", "val", "test")


def yolo_to_coco(prepared_dir: Path, classes: list[ClassDef]) -> dict[str, Path]:
    """
    Create COCO annotation files from an augmented YOLO directory.
    Input: the prepared YOLO directory, post-augmentation, and the class list.
    Output: 3 annotations files and path {"train": /train/annotations.json, "val": ..., "test": ...}.

    Note:
    1. COCO category_id = ClassDef.class_id + 1 (index 0 is reserved for background).
    2. COCO bbox is absolute-pixel [x_min, y_min, width, height].
    3. Negative chips (empty .txt) still get an image entry with no annotations.
    """
    prepared_dir = Path(prepared_dir)

    categories = [
        {"id": c.class_id + 1, "name": c.class_name}
        for c in sorted(classes, key=lambda c: c.class_id)
    ]

    out_paths: dict[str, Path] = {}

    for split in SPLITS:
        images_dir = prepared_dir / split / "images"
        labels_dir = prepared_dir / split / "labels"
        if not images_dir.is_dir():
            continue

        images: list[dict] = []
        annotations: list[dict] = []
        ann_id = 1

        for image_id, img_path in enumerate(sorted(images_dir.glob("*.png")), start=1):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            height, width = img.shape[:2]

            images.append({
                "id": image_id,
                "file_name": img_path.name,
                "width": width,
                "height": height,
            })

            lbl_path = labels_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue

            bboxes, class_ids = read_yolo_labels(lbl_path)
            for (xc, yc, w, h), class_id in zip(bboxes, class_ids):
                # normalized cxcywh -> absolute-pixel xywh
                bw = w * width
                bh = h * height
                x = xc * width - bw / 2.0
                y = yc * height - bh / 2.0

                # clamp to image bounds
                x = float(max(0.0, min(width, x)))
                y = float(max(0.0, min(height, y)))
                bw = float(max(0.0, min(width - x, bw)))
                bh = float(max(0.0, min(height - y, bh)))
                if bw <= 0 or bh <= 0:
                    continue

                annotations.append({
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": int(class_id) + 1,
                    "bbox": [x, y, bw, bh],
                    "area": bw * bh,
                    "iscrowd": 0,
                })
                ann_id += 1

        coco = {"images": images, "annotations": annotations, "categories": categories}
        out_path = prepared_dir / split / "annotations.json"
        with open(out_path, "w") as f:
            json.dump(coco, f)
        out_paths[split] = out_path

    return out_paths


class CocoDetection(Dataset):
    """
    Reads a split's images + COCO annotations.json and yields (image, target)
    pairs in the format torchvision detection models expect.

    __getitem__ returns:
        image:  FloatTensor [3, H, W] in [0, 1]
        target: {
            "boxes":    FloatTensor [N, 4] absolute xyxy,
            "labels":   Int64Tensor [N]   (== category_id, i.e. class_id + 1),
            "image_id": Int64Tensor [1],
            "area":     FloatTensor [N],
            "iscrowd":  Int64Tensor [N],
        }
    Negative chips yield N = 0 (empty boxes/labels).
    """

    def __init__(self, images_dir: Path, annotation_json: Path, transforms=None):
        self.images_dir = Path(images_dir)
        self.transforms = transforms

        with open(annotation_json) as f:
            coco = json.load(f)

        self.images = coco["images"]
        self.anns_by_image: dict[int, list[dict]] = {}
        for ann in coco["annotations"]:
            self.anns_by_image.setdefault(ann["image_id"], []).append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img_info = self.images[idx]
        img_path = self.images_dir / img_info["file_name"]

        img_bgr = cv2.imread(str(img_path))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0   # [3, H, W]

        anns = self.anns_by_image.get(img_info["id"], [])
        boxes = []
        labels = []
        areas = []
        iscrowd = []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x + w, y + h])               # xywh -> xyxy
            labels.append(ann["category_id"])
            areas.append(ann["area"])
            iscrowd.append(ann.get("iscrowd", 0))

        if boxes:
            boxes_t = torch.as_tensor(boxes, dtype=torch.float32)
            labels_t = torch.as_tensor(labels, dtype=torch.int64)
            areas_t = torch.as_tensor(areas, dtype=torch.float32)
            iscrowd_t = torch.as_tensor(iscrowd, dtype=torch.int64)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
            areas_t = torch.zeros((0,), dtype=torch.float32)
            iscrowd_t = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([img_info["id"]], dtype=torch.int64),
            "area": areas_t,
            "iscrowd": iscrowd_t,
        }

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target


def detection_collate_fn(batch):
    """
    torchvision detection models accept lists of images/targets
    """
    return tuple(zip(*batch))