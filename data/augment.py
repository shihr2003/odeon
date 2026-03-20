"""
Bbox-safe augmentation using albumentations. Only augments positive (labeled) chips.
Casey Shi
"""
from config import *
import numpy as np
import rasterio
import albumentations as A

from data.prepare import read_yolo_labels, write_yolo_labels


def build_augmentation_pipeline(aug_cfg: AugmentationConfig, bbox_format: str="yolo") -> A.Compose:
    """
    Builds an albumentations Compose pipeline from AugmentationConfig.
    All transforms are bbox-safe via BboxParams with YOLO format.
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
            label_fields=["class_ids"],
            min_visibility=0.2,         # drop bboxes that lose >80% area
        )
    )


def augment_training_data(prepared_dir: Path,
                          aug_cfg: AugmentationConfig,
                          ) -> int:
    """
    Augments only chips in the training split.
    For each chip, generates aug_cfg.n_augmentations augmented copies saved alongside originals.
    Returns total number of augmented chips created.
    """
    pipeline = build_augmentation_pipeline(aug_cfg)
    images_dir = prepared_dir / "train" / "images"
    labels_dir = prepared_dir / "train" / "labels"
    count = 0

    for img_path in sorted(images_dir.glob("*.tif")):
        chip_id = img_path.stem
        lbl_path = labels_dir / f"{chip_id}.txt"
        bboxes, class_ids = read_yolo_labels(lbl_path)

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
        with rasterio.open(img_path) as src:
            image = np.transpose(src.read(), (1, 2, 0))     # (C,H,W) -> (H,W,C)
            profile = src.profile.copy()

        for k in range(1, aug_cfg.n_augmentations + 1):
            # Retry up to 5 times if augmentation produces an identical image
            max_retries = 5
            for attempt in range(max_retries):
                augmented = pipeline(
                    image=image,
                    bboxes=bboxes,
                    class_ids=class_ids,
                )
                if not np.array_equal(augmented["image"], image):
                    break

            # Save augmented image
            aug_id = f"{chip_id}_aug{k}"
            aug_img_path = images_dir / f"{aug_id}.tif"
            aug_chw = np.transpose(augmented["image"], (2, 0, 1))
            profile.update(dtype=aug_chw.dtype)
            with rasterio.open(aug_img_path, "w", **profile) as dst:
                dst.write(aug_chw)

            # Save augmented labels
            write_yolo_labels(
                labels_dir / f"{aug_id}.txt",
                augmented["bboxes"],
                augmented["class_ids"],
            )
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
    orig_images = sorted(images_dir_test.glob("*.tif"))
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
    all_images = sorted(images_dir_test.glob("*.tif"))
    all_labels = sorted(labels_dir_test.glob("*.txt"))
    aug_images = [p for p in all_images if "_aug" in p.stem]
    print(f"After augmentation: {len(all_images)} images, {len(all_labels)} labels")
    print(f"  Original: {len(all_images) - len(aug_images)}, Augmented: {len(aug_images)}")