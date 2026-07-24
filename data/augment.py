"""
Bbox-safe augmentation using albumentations. Only augments train dataset.
Casey Shi
"""
from config import *
import random
import numpy as np
import cv2
import albumentations as A

from data.prepare import read_yolo_labels, write_yolo_labels


def build_augmentation_pipeline(aug_cfg: AugmentationConfig, bbox_format: str="yolo") -> A.Compose:
    """
    Builds an albumentations Compose pipeline from AugmentationConfig.
    All transforms are bbox-safe via BboxParams with YOLO format.
    Seed is passed directly to A.Compose so albumentations' internal RNG is reproducible.
    """
    transforms = []

    if aug_cfg.horizontal_flip:
        transforms.append(A.HorizontalFlip(p=0.5))

    if aug_cfg.vertical_flip:
        transforms.append(A.VerticalFlip(p=0.5))

    if aug_cfg.random_rotate_degrees > 0:
        transforms.append(A.Rotate(
            limit=aug_cfg.random_rotate_degrees,
            border_mode=0,          # constant fill (black) for rotation padding
            p=0.5,
        ))

    if aug_cfg.random_brightness > 0 or aug_cfg.random_contrast > 0:
        transforms.append(A.RandomBrightnessContrast(
            brightness_limit=aug_cfg.random_brightness,
            contrast_limit=aug_cfg.random_contrast,
            p=0.5,
        ))

    if aug_cfg.gaussian_noise_std > 0:
        transforms.append(A.GaussNoise(
            std_range=(aug_cfg.gaussian_noise_std, aug_cfg.gaussian_noise_std),
            p=0.5,
        ))

    return A.Compose(
        transforms,
        bbox_params=A.BboxParams(
            format=bbox_format,
            # feature_ids ride along with class_ids so augmented boxes stay
            # linked to their source GeoJSON feature (and its attributes)
            label_fields=["class_ids", "feature_ids"],
            min_visibility=0.2,         # drop bboxes that lose >80% area
        ),
        seed=aug_cfg.random_seed,
    )


def augment_training_data(prepared_dir: Path,
                          aug_cfg: AugmentationConfig,
                          manifest: dict = None,
                          ) -> int:
    """
    Augments only chips in the training split.
    For each chip, generates aug_cfg.n_augmentations augmented copies saved alongside originals.
    Returns total number of augmented chips created.
    If a dataset manifest is given, each augmented chip is appended to it
    (augmented_from set, boxes keeping their source feature_ids).
    """
    # Seed global RNG state for albumentations (which reads from np.random internally)
    random.seed(aug_cfg.random_seed)
    np.random.seed(aug_cfg.random_seed)

    manifest_chips = {}
    if manifest is not None:
        from data.manifest import chips_by_id
        manifest_chips = chips_by_id(manifest)

    pipeline = build_augmentation_pipeline(aug_cfg)
    images_dir = prepared_dir / "train" / "images"
    labels_dir = prepared_dir / "train" / "labels"
    count = 0

    for img_path in sorted(p for p in images_dir.glob("*.png") if "_aug" not in p.stem):
        chip_id = img_path.stem
        lbl_path = labels_dir / f"{chip_id}.txt"
        bboxes, class_ids = read_yolo_labels(lbl_path)

        # Source-feature link per box (aligned with the label file's line order)
        parent_record = manifest_chips.get(chip_id)
        if parent_record and len(parent_record["boxes"]) == len(bboxes):
            feature_ids = [b["feature_id"] for b in parent_record["boxes"]]
        else:
            feature_ids = [-1] * len(bboxes)

        # Clamp bboxes so derived corners stay in [0, 1]
        clamped = []
        for xc, yc, w, h in bboxes:
            w = max(0.0, min(1.0, w))
            h = max(0.0, min(1.0, h))
            xc = max(w / 2, min(1.0 - w / 2, xc))
            yc = max(h / 2, min(1.0 - h / 2, yc))
            clamped.append([xc, yc, w, h])
        bboxes = clamped

        # Read image as (H, W, C) for albumentations
        image = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)      # (H, W, C) BGR
        if image.ndim == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)            # convert to RGB for albumentations

        for k in range(1, aug_cfg.n_augmentations + 1):
            # Retry up to 5 times if augmentation produces an identical image
            max_retries = 5
            for attempt in range(max_retries):
                augmented = pipeline(
                    image=image,
                    bboxes=bboxes,
                    class_ids=class_ids,
                    feature_ids=feature_ids,
                )
                if not np.array_equal(augmented["image"], image):
                    break

            # Save augmented image as plain PNG via cv2
            aug_id = f"{chip_id}_aug{k}"
            aug_img_path = images_dir / f"{aug_id}.png"
            aug_bgr = cv2.cvtColor(augmented["image"], cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(aug_img_path), aug_bgr)

            # Save augmented labels
            write_yolo_labels(
                labels_dir / f"{aug_id}.txt",
                augmented["bboxes"],
                augmented["class_ids"],
            )

            # Record the augmented chip in the manifest (no geo bounds: the
            # transformed image is no longer georeferenced)
            if manifest is not None:
                manifest["chips"].append({
                    "chip_id": aug_id,
                    "split": "train",
                    "kind": parent_record["kind"] if parent_record else "pos",
                    "source_image": parent_record["source_image"] if parent_record else None,
                    "crs_epsg": parent_record["crs_epsg"] if parent_record else None,
                    "bounds": None,
                    "boxes": [
                        {"feature_id": int(fid), "class_id": int(cls),
                         "bbox": [float(v) for v in bbox]}
                        for bbox, cls, fid in zip(augmented["bboxes"],
                                                  augmented["class_ids"],
                                                  augmented["feature_ids"])
                    ],
                    "augmented_from": chip_id,
                })
            count += 1

    return count

# python data/augment.py testing
if __name__ == "__main__":

    prepared_dir_test = Path("/Users/yesac/Schmidt/ODEON/dev_testing/prepared_test5_aug")
    aug_cfg_test = AugmentationConfig(horizontal_flip=True,
                                      vertical_flip=True,
                                      random_rotate_degrees=0,
                                      random_brightness=0.25,
                                      random_contrast=0.25,
                                      gaussian_noise_std=0,
                                      n_augmentations=2,
                                      custom_transforms=None
                                      )

    images_dir_test = prepared_dir_test / "train" / "images"
    labels_dir_test = prepared_dir_test / "train" / "labels"

    # Count originals before augmentation
    orig_images = sorted(images_dir_test.glob("*.png"))
    orig_labels = sorted(labels_dir_test.glob("*.txt"))
    pos_count = sum(1 for p in orig_labels if p.read_text().strip())
    neg_count = len(orig_labels) - pos_count
    print(f"Before augmentation: {len(orig_images)} images, {len(orig_labels)} labels "
          f"({pos_count} pos, {neg_count} neg)")

    # --- Test 1: build_augmentation_pipeline ---
    print("\n--- Test 1: build_augmentation_pipeline ---")
    pipeline_test = build_augmentation_pipeline(aug_cfg_test)
    print(f"Pipeline transforms: {[t.__class__.__name__ for t in pipeline_test.transforms]}")

    # --- Test 2: augment_training_data ---
    print(f"\n--- Test 2: augment_training_data (n_augmentations={aug_cfg_test.n_augmentations}) ---")
    aug_count = augment_training_data(prepared_dir_test, aug_cfg_test)
    print(f"Created {aug_count} augmented chips.")

    # Count totals after augmentation
    all_images = sorted(images_dir_test.glob("*.png"))
    all_labels = sorted(labels_dir_test.glob("*.txt"))
    aug_images = [p for p in all_images if "_aug" in p.stem]
    print(f"After augmentation: {len(all_images)} images, {len(all_labels)} labels")
    print(f"  Original: {len(all_images) - len(aug_images)}, Augmented: {len(aug_images)}")