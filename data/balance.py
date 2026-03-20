"""
Class balancing for imbalanced archaeological datasets.
Supports oversampling (duplicate minority), undersampling (reduce majority),
and weighted loss (inverse-frequency weights on ClassDef).
Treats negatives as their own class.
Casey Shi
"""

from config import *
from data.prepare import _class_key
from collections import defaultdict
from dataclasses import replace
import random


def compute_class_distribution(chips: list[Chip],
                               split: str = "train"
                               ) -> dict[str, list[Chip]]:
    """
    Groups chips by class key for a given split.
    Returns {class_key: [chip, ...]} where class_key is 'neg' for NegChip
    or comma-joined class_ids for PosChip.
    """
    groups: dict[str, list[Chip]] = defaultdict(list)
    for chip in chips:
        if chip.data_split == split:
            groups[_class_key(chip)].append(chip)
    return dict(groups)


def compute_class_weights(class_dist: dict[str, list[Chip]]) -> dict[str, float]:
    """
    Inverse-frequency weights: total / (n_classes * count) * 100%.
    """
    n_classes = len(class_dist)
    total = sum(len(chips) for chips in class_dist.values())

    weights = {}
    for key, chips in class_dist.items():
        weights[key] = total / (n_classes * len(chips))

    # normalize: min weight = 1.0
    min_w = min(weights.values())
    return {k: w / min_w for k, w in weights.items()}


def oversample(chips: list[Chip],
               target: int,
               seed: int = 42
               ) -> list[Chip]:
    """
    Duplicates minority-class chips (below target) up to target count.
    Classes already at or above target are left unchanged.
    Creates new Chip instances with chip_id += '_dup{k}', same chip_path.
    Only affects train split.
    """
    rng = random.Random(seed)
    others = [c for c in chips if c.data_split != "train"]

    dist = compute_class_distribution(chips, split="train")
    if not dist:
        return chips

    result = [c for c in chips if c.data_split == "train"]
    for key, group in dist.items():
        deficit = target - len(group)
        if deficit <= 0:
            continue
        dup_pool = group.copy()
        rng.shuffle(dup_pool)
        for k in range(deficit):
            src = dup_pool[k % len(dup_pool)]
            dup = replace(src, chip_id=f"{src.chip_id}_dup{k + 1}")
            result.append(dup)

    return result + others


def undersample(chips: list[Chip],
                target: int,
                seed: int = 42
                ) -> list[Chip]:
    """
    Removes majority-class chips (above target) down to target count.
    Classes already at or below target are left unchanged.
    Only affects train split.
    """
    rng = random.Random(seed)
    others = [c for c in chips if c.data_split != "train"]

    dist = compute_class_distribution(chips, split="train")
    if not dist:
        return chips

    result = []
    for key, group in dist.items():
        if len(group) <= target:
            result.extend(group)
        else:
            result.extend(rng.sample(group, target))

    return result + others


def balance_chips_pipeline(chips: list[Chip],
                  bal_cfg: BalanceConfig,
                  classes: list[ClassDef],
                  seed: int = 42
                  ) -> list[Chip]:
    """
    Orchestrates class balancing:
    1. Oversample minority classes (if ratio > 1 or auto_ratio)
    2. Undersample majority classes (if ratio < 1 or auto_ratio)
    3. Compute class weights and update ClassDef.weight in-place

    Returns balanced chip list. ClassDef weights are updated in-place.
    """
    balanced = chips

    # Compute class distribution
    dist = compute_class_distribution(balanced, split="train")
    if not dist:
        return balanced

    counts = [len(v) for v in dist.values()]

    # Determine target count: auto uses median, manual uses ratios applied to max/min
    if bal_cfg.auto_ratio:
        target = int(sorted(counts)[len(counts) // 2])  # median class count
    else:
        target = None  # compute per-operation below

    # Step 1: oversample minority classes (below target)
    if bal_cfg.auto_ratio:
        balanced = oversample(balanced, target, seed)
    elif bal_cfg.oversample_ratio > 1:
        os_target = int(max(counts) * bal_cfg.oversample_ratio)
        balanced = oversample(balanced, os_target, seed)

    # Step 2: undersample majority classes (above target)
    if bal_cfg.auto_ratio:
        balanced = undersample(balanced, target, seed)
    elif bal_cfg.undersample_ratio < 1:
        us_target = int(min(counts) * bal_cfg.undersample_ratio)
        balanced = undersample(balanced, us_target, seed)

    # Step 3: update ClassDef weights for weighted loss
    if bal_cfg.weighted_loss:
        # recompute weights from balanced distribution
        bal_dist = compute_class_distribution(balanced, split="train")
        bal_weights = compute_class_weights(bal_dist)
        for cls in classes:
            key = str(cls.class_id)
            if key in bal_weights:
                cls.weight = bal_weights[key]

    return balanced


# python data/balance.py testing
if __name__ == "__main__":

    from collections import Counter
    from data_io.raster import read_all_images
    from data_io.vector import parse_classes_file, read_geojson
    from tiling.positive import extract_positive_chips
    from tiling.negative import extract_neg_centers
    from data.prepare import split_dataset, create_prepared_dirs, format_yolo, write_data_yaml

    # --- Setup: same test data as other modules ---
    label_path_test = Path("/Users/yesac/Schmidt/ODEON/dev_testing/labels_03191600.geojson")
    classes_def_test = Path("/Users/yesac/Schmidt/Outputs/20260316_2CORONA/training_data/classes.txt")
    images_src_dir_test = Path("/Users/yesac/Schmidt/20260319_test_CORONA/input/")
    chip_cfg_test = ChipConfig(chip_size=512, rand_offset_max=128, nodata_max_fraction=0.25)
    output_dir_pos_test = Path("/Users/yesac/Schmidt/ODEON/dev_testing/pos_chip_test2/")
    output_dir_neg_test = Path("/Users/yesac/Schmidt/ODEON/dev_testing/neg_chip_test2/")
    prepared_out_dir_test = Path("/Users/yesac/Schmidt/ODEON/dev_testing/prepared_balance_test2/")

    neg_cfg_test = NegSamplingConfig(neg_count=100, min_distance_px=1000)
    split_cfg_test = SplitConfig(train_ratio=0.7, val_ratio=0.15, stratify_by_class=True, random_seed=42)
    bal_cfg_test = BalanceConfig(weighted_loss=True, auto_ratio=True)

    # Load data
    images_src_test = read_all_images(images_src_dir_test)
    labels_gdf_test = read_geojson(label_path_test)
    classes_test = parse_classes_file(classes_def_test)

    # Generate chips
    print("--- Generating positive chips ---")
    pos_chips_test = extract_positive_chips(
        labels_gdf=labels_gdf_test, images_src=images_src_test,
        chip_cfg=chip_cfg_test, pos_output_dir=output_dir_pos_test, model_type="yolo",
    )
    print(f"Created {len(pos_chips_test)} positive chips.")

    pos_centers_test = [(c.center_geo[0], c.center_geo[1]) for c in pos_chips_test]

    print("\n--- Generating negative chips ---")
    neg_chips_test = extract_neg_centers(
        neg_cfg=neg_cfg_test, images_src=images_src_test,
        chip_cfg=chip_cfg_test, neg_output_dir=output_dir_neg_test,
        pos_centers=pos_centers_test,
    )
    print(f"Created {len(neg_chips_test)} negative chips.")

    all_chips_test: list[Chip] = pos_chips_test + neg_chips_test
    print(f"\nTotal chips: {len(all_chips_test)} ({len(pos_chips_test)} pos, {len(neg_chips_test)} neg)")

    # Split first
    split_chips_test = split_dataset(all_chips_test, split_cfg_test)

    # --- Test 1: compute_class_distribution ---
    print("\n--- Test 1: compute_class_distribution ---")
    dist = compute_class_distribution(split_chips_test, split="train")
    for key in sorted(dist):
        print(f"  class '{key}': {len(dist[key])} train chips")

    # --- Test 2: compute_class_weights ---
    print("\n--- Test 2: compute_class_weights ---")
    weights = compute_class_weights(dist)
    for key in sorted(weights):
        print(f"  class '{key}': weight = {weights[key]:.3f}")

    # --- Test 3: balance_chips (auto_ratio) ---
    print("\n--- Test 3: balance_chips (auto_ratio=True) ---")
    print("Before balancing:")
    before_dist = compute_class_distribution(split_chips_test, split="train")
    for key in sorted(before_dist):
        print(f"  class '{key}': {len(before_dist[key])} chips")

    balanced_chips_test = balance_chips_pipeline(split_chips_test, bal_cfg_test, classes_test, seed=42)

    print("After balancing:")
    after_dist = compute_class_distribution(balanced_chips_test, split="train")
    for key in sorted(after_dist):
        print(f"  class '{key}': {len(after_dist[key])} chips")

    # Check that duplicates have _dup in chip_id and same chip_path
    dups = [c for c in balanced_chips_test if "_dup" in c.chip_id]
    print(f"\n  Duplicated chips created: {len(dups)}")
    if dups:
        sample = dups[0]
        orig_id = sample.chip_id.split("_dup")[0]
        orig = next((c for c in balanced_chips_test if c.chip_id == orig_id), None)
        if orig:
            print(f"  Sample dup: {sample.chip_id} -> same path as {orig.chip_id}? {sample.chip_path == orig.chip_path}")

    # Check ClassDef weights updated
    print("\n  ClassDef weights after balance:")
    for cls in classes_test:
        print(f"    {cls.class_name} (id={cls.class_id}): weight = {cls.weight:.3f}")

    # --- Test 4: full pipeline (balance → format_yolo → data.yaml) ---
    print("\n--- Test 4: full pipeline ---")
    prepared_dir = create_prepared_dirs(prepared_out_dir_test)
    format_yolo(balanced_chips_test, prepared_dir)

    for split in ("train", "val", "test"):
        img_count = len(list((prepared_dir / split / "images").glob("*.tif")))
        lbl_count = len(list((prepared_dir / split / "labels").glob("*.txt")))
        print(f"  {split}: {img_count} images, {lbl_count} labels")

    yaml_path = write_data_yaml(
        prepared_out_dir=prepared_dir, classes=classes_test,
        train_path=prepared_dir / "train" / "images",
        val_path=prepared_dir / "val" / "images",
        test_path=prepared_dir / "test" / "images",
    )
    print(f"\n  data.yaml written to: {yaml_path}")
    print(f"  Contents:\n{yaml_path.read_text()}")
