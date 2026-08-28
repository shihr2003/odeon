"""
Polygon-aware, re-runnable augmentation using albumentations. Only augments the
training split.

Augmentation is a separate, idempotent preparation step (its own job / CLI
workflow): it reads each source train chip's labels from the manifest — so it
picks up the user's chip edits and any polygons — wipes the previously generated
augmented copies, and regenerates them from scratch. When a chip carries polygon
(segmentation) labels, the polygon vertices ride through the same transform as
the image (as keypoints), so the rings stay valid; the box's bbox is then
re-derived from its augmented ring so the two never disagree. Bbox-only chips
behave exactly as before.
Casey Shi
"""
from config import *
import random
from collections import defaultdict
import numpy as np
import cv2
import albumentations as A

from data.prepare import write_yolo_labels


def build_augmentation_pipeline(aug_cfg: AugmentationConfig, bbox_format: str = "yolo") -> A.Compose:
    """
    Builds an albumentations Compose pipeline from AugmentationConfig.
    Boxes ride as YOLO bboxes; polygon vertices ride as keypoints so both are
    transformed consistently with the image. An `instances` label links each box
    to its keypoints (via `kp_instances`) so the ring can be regrouped afterwards.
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
            # class_ids + feature_ids ride along so augmented boxes stay linked to
            # their source feature; `instances` links each surviving box back to
            # its polygon keypoints (regrouped by kp_instances after the transform).
            label_fields=["class_ids", "feature_ids", "instances"],
            min_visibility=0.2,         # drop bboxes that lose >80% area
        ),
        # remove_invisible=False keeps every vertex (a rotate may push one out of
        # frame) so a surviving box never loses part of its ring; we clamp after.
        keypoint_params=A.KeypointParams(
            format="xy", label_fields=["kp_instances"], remove_invisible=False),
        seed=aug_cfg.random_seed,
    )


def _bbox_from_ring(ring: list[float]) -> list[float]:
    """Normalized (xc, yc, w, h) enclosing a flat normalized polygon ring."""
    xs, ys = ring[0::2], ring[1::2]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    return [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]


def clear_existing_augmentations(prepared_dir: Path, manifest: dict) -> int:
    """
    Remove previously generated augmented chips so augmentation can be re-run
    cleanly after editing: deletes the *_aug* images/labels on disk and drops the
    augmented chip records from the manifest. Returns the number of files removed.
    (The split's COCO file is rebuilt wholesale afterwards, so nothing to do here.)
    """
    images_dir = prepared_dir / "train" / "images"
    labels_dir = prepared_dir / "train" / "labels"
    removed = 0
    for path in list(images_dir.glob("*_aug*.png")) + list(labels_dir.glob("*_aug*.txt")):
        path.unlink()
        removed += 1
    manifest["chips"] = [c for c in manifest["chips"] if not c.get("augmented_from")]
    return removed


def augment_training_data(prepared_dir: Path,
                          aug_cfg: AugmentationConfig,
                          manifest: dict,
                          ) -> int:
    """
    (Re)generate augmented copies of the training-split chips. Idempotent: any
    previously generated augmented chips are cleared first. Labels are read from
    the manifest (the source of truth — reflects chip edits and polygons), so an
    edit-then-re-augment cycle picks the change up. Each source chip yields
    aug_cfg.n_augmentations copies. Returns the number of augmented chips created.
    The augmented chip records (boxes, and polygons when present) are appended to
    the manifest in place; the caller rewrites the manifest and rebuilds COCO.
    """
    prepared_dir = Path(prepared_dir)
    # Seed global RNG state for albumentations (which reads from np.random internally)
    random.seed(aug_cfg.random_seed)
    np.random.seed(aug_cfg.random_seed)

    clear_existing_augmentations(prepared_dir, manifest)

    pipeline = build_augmentation_pipeline(aug_cfg)
    images_dir = prepared_dir / "train" / "images"
    labels_dir = prepared_dir / "train" / "labels"
    count = 0
    new_records: list[dict] = []

    # Source (non-augmented) train chips, in manifest order.
    sources = [c for c in manifest["chips"]
               if c["split"] == "train" and not c.get("augmented_from")]

    for record in sources:
        chip_id = record["chip_id"]
        img_path = images_dir / f"{chip_id}.png"
        if not img_path.exists():
            continue

        # Read image as (H, W, C) for albumentations
        image = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)      # (H, W, C) BGR
        if image is None:
            continue
        if image.ndim == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)            # RGB for albumentations
        img_h, img_w = image.shape[:2]

        # Assemble albumentations inputs from the manifest boxes. Clamp bboxes so
        # derived corners stay in [0, 1]; feed polygon vertices as pixel keypoints.
        bboxes, class_ids, feature_ids, instances = [], [], [], []
        keypoints, kp_instances = [], []
        for i, box in enumerate(record.get("boxes", [])):
            xc, yc, w, h = box["bbox"]
            w = max(0.0, min(1.0, w))
            h = max(0.0, min(1.0, h))
            xc = max(w / 2, min(1.0 - w / 2, xc))
            yc = max(h / 2, min(1.0 - h / 2, yc))
            bboxes.append([xc, yc, w, h])
            class_ids.append(int(box["class_id"]))
            feature_ids.append(int(box.get("feature_id", -1)))
            instances.append(i)
            ring = box.get("polygon")
            if ring:
                for k in range(0, len(ring) - 1, 2):
                    keypoints.append((ring[k] * img_w, ring[k + 1] * img_h))
                    kp_instances.append(i)

        for k in range(1, aug_cfg.n_augmentations + 1):
            # Retry up to 5 times if augmentation produces an identical image
            for _attempt in range(5):
                augmented = pipeline(
                    image=image, bboxes=bboxes, class_ids=class_ids,
                    feature_ids=feature_ids, instances=instances,
                    keypoints=keypoints, kp_instances=kp_instances,
                )
                if not np.array_equal(augmented["image"], image):
                    break

            # Regroup transformed vertices per source instance id.
            rings_px: dict[int, list] = defaultdict(list)
            for (x, y), inst in zip(augmented["keypoints"], augmented["kp_instances"]):
                rings_px[int(inst)].append((x, y))

            aug_boxes, out_bboxes, out_classes = [], [], []
            for bbox, cid, fid, inst in zip(augmented["bboxes"], augmented["class_ids"],
                                            augmented["feature_ids"], augmented["instances"]):
                entry = {"feature_id": int(fid), "class_id": int(cid)}
                ring_px = rings_px.get(int(inst))
                ring = None
                if ring_px and len(ring_px) >= 3:
                    ring = []
                    for (x, y) in ring_px:
                        ring.append(round(min(1.0, max(0.0, x / img_w)), 6))
                        ring.append(round(min(1.0, max(0.0, y / img_h)), 6))
                    derived = _bbox_from_ring(ring)
                    if derived[2] < 1e-3 or derived[3] < 1e-3:
                        ring = None                 # collapsed ring: keep bbox only
                if ring is not None:
                    entry["polygon"] = ring
                    entry["bbox"] = [round(v, 6) for v in _bbox_from_ring(ring)]
                else:
                    entry["bbox"] = [round(float(v), 6) for v in bbox]
                aug_boxes.append(entry)
                out_bboxes.append(entry["bbox"])
                out_classes.append(entry["class_id"])

            # Save augmented image + YOLO (bbox) label file
            aug_id = f"{chip_id}_aug{k}"
            aug_bgr = cv2.cvtColor(augmented["image"], cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(images_dir / f"{aug_id}.png"), aug_bgr)
            write_yolo_labels(labels_dir / f"{aug_id}.txt", out_bboxes, out_classes)

            # Record the augmented chip (no geo bounds: the transformed image is
            # no longer georeferenced). Polygons ride along when present.
            new_records.append({
                "chip_id": aug_id,
                "split": "train",
                "kind": record["kind"],
                "source_image": record.get("source_image"),
                "crs_epsg": record.get("crs_epsg"),
                "bounds": None,
                "boxes": aug_boxes,
                "augmented_from": chip_id,
            })
            count += 1

    manifest["chips"].extend(new_records)
    return count

# python data/augment.py testing
if __name__ == "__main__":
    from data.manifest import load_manifest, write_manifest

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

    manifest_test = load_manifest(prepared_dir_test)

    # --- Test 1: build_augmentation_pipeline ---
    print("\n--- Test 1: build_augmentation_pipeline ---")
    pipeline_test = build_augmentation_pipeline(aug_cfg_test)
    print(f"Pipeline transforms: {[t.__class__.__name__ for t in pipeline_test.transforms]}")

    # --- Test 2: augment_training_data (idempotent, manifest-sourced) ---
    print(f"\n--- Test 2: augment_training_data (n_augmentations={aug_cfg_test.n_augmentations}) ---")
    aug_count = augment_training_data(prepared_dir_test, aug_cfg_test, manifest_test)
    write_manifest(manifest_test, prepared_dir_test)
    print(f"Created {aug_count} augmented chips.")
