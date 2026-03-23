"""
Creates suitable formats of split datasets for different models.
Casey Shi
"""
from config import *
import shutil
import random
import yaml
import cv2
import numpy as np
import rasterio
from collections import defaultdict


def create_prepared_dirs(out_dir: Path) -> Path:
    """
    Creates directory structure: out_dir/{train, val, test}/{images, labels, masks}      # masks for future seg tasks
    Returns prepared_out_dir.
    """
    prepared_out_dir = Path(out_dir)
    for split in ("train", "val", "test"):
        for subfolder in ("images", "labels", "masks"):
            (prepared_out_dir / split / subfolder).mkdir(parents=True, exist_ok=True)
    return prepared_out_dir


def split_dataset(chips: list[Chip],
                  split_config: SplitConfig
                  ) -> list[Chip]:
    """
    Populates the data_split attribute of each Chip class object and returns the updated Chip list.
    If stratify_by_class (in SplitConfig; neg is also considered a class) is True, return stratified Chip class.
    """
    rng = random.Random(split_config.random_seed)

    if not split_config.stratify_by_class:
        shuffled = list(chips)
        rng.shuffle(shuffled)
        _assign_splits(shuffled, split_config)
        return shuffled

    # Group chips by class key for stratified splitting
    groups: dict[str, list[Chip]] = defaultdict(list)
    for chip in chips:
        key = _class_key(chip)
        groups[key].append(chip)

    result = []
    for key in sorted(groups):
        group = groups[key]
        rng.shuffle(group)
        _assign_splits(group, split_config)
        result.extend(group)

    return result


def _class_key(chip: Chip) -> str:
    """Returns a stratification key: class ids for positive chips, 'neg' for negative chips."""
    if isinstance(chip, PosChip):
        return ",".join(str(c) for c in sorted(chip.class_ids))
    return "neg"


def _assign_splits(chips: list[Chip], cfg: SplitConfig) -> None:
    """Assigns data_split in-place based on train/val/test ratios."""
    n = len(chips)
    n_train = int(n * cfg.train_ratio)
    n_val = int(n * cfg.val_ratio)

    for i, chip in enumerate(chips):
        if i < n_train:
            chip.data_split = "train"
        elif i < n_train + n_val:
            chip.data_split = "val"
        else:
            chip.data_split = "test"


def read_yolo_labels(label_path: Path) -> tuple[list[list[float]], list[int]]:
    """
    Reads a YOLO .txt label file.
    Returns (bboxes, class_ids) where bboxes are [[x_c, y_c, w, h], ...].
    """
    bboxes = []
    class_ids = []

    text = label_path.read_text().strip()
    if not text:
        return bboxes, class_ids

    for line in text.splitlines():
        parts = line.split()
        class_ids.append(int(parts[0]))
        bboxes.append([float(v) for v in parts[1:5]])

    return bboxes, class_ids


def write_yolo_labels(label_path: Path, bboxes: list, class_ids: list[int]) -> None:
    """Writes bboxes and class_ids to a YOLO .txt label file."""
    if not bboxes:
        label_path.write_text("")
        return

    lines = [f"{int(cls)} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}"
             for cls, b in zip(class_ids, bboxes)]
    label_path.write_text("\n".join(lines) + "\n")


def format_yolo(split_chips: list[Chip],
                prepared_out_dir: Path
                ) -> None:
    """
    For each chip, copies image to images/ folder within prepared_out_dir and writes a YOLO .txt label file in labels/.
    Format of the label file: one line per bbox, class_id x_center y_center width height.
    Negative chips get an empty .txt.
    """
    for chip in split_chips:
        split_dir = prepared_out_dir / chip.data_split
        img_dst = split_dir / "images" / f"{chip.chip_id}.png"
        lbl_dst = split_dir / "labels" / f"{chip.chip_id}.txt"

        # Re-save as plain PNG via cv2 to strip geo metadata (avoids YOLO TIFF warnings)
        with rasterio.open(chip.chip_path) as src:
            chip_array = src.read()                                  # (C, H, W)
        img_hwc = np.transpose(chip_array, (1, 2, 0))               # (H, W, C)
        if img_hwc.shape[2] == 3:
            img_hwc = cv2.cvtColor(img_hwc, cv2.COLOR_RGB2BGR)      # rasterio reads RGB, cv2 expects BGR
        cv2.imwrite(str(img_dst), img_hwc)

        if isinstance(chip, PosChip) and chip.label_bboxes:
            bboxes = [[xc, yc, w, h] for _, xc, yc, w, h in chip.label_bboxes]
            class_ids = [int(cls) for cls, *_ in chip.label_bboxes]
            write_yolo_labels(lbl_dst, bboxes, class_ids)
        else:
            write_yolo_labels(lbl_dst, [], [])


def write_data_yaml(prepared_out_dir: Path,
                    classes: list[ClassDef],
                    train_path: Path,
                    val_path: Path,
                    test_path: Path,
                    ) -> Path:
    """
    Write data.yaml for yolo format (for now). Returns path to data.yaml in the out_dir folder.
    """
    data = {
        "path": str(prepared_out_dir),
        "train": str(train_path),
        "val": str(val_path),
        "test": str(test_path),
        "nc": len(classes),
        "names": {cls.class_id: cls.class_name for cls in classes},
        "class_weights": {cls.class_id: cls.weight for cls in classes},
    }

    yaml_path = prepared_out_dir / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    return yaml_path

# python data/prepare.py testing
if __name__ == "__main__":

    from collections import Counter
    from data_io.raster import read_all_images
    from data_io.vector import parse_classes_file, read_geojson
    from tiling.positive import extract_positive_chips
    from tiling.negative import extract_neg_centers

    # --- Setup: same test data as positive.py and negative.py ---
    label_path_test = Path("/Users/yesac/Schmidt/ODEON/dev_testing/labels_03191600.geojson")
    classes_def_test = Path("/Users/yesac/Schmidt/Outputs/20260316_2CORONA/training_data/classes.txt")
    images_src_dir_test = Path("/Users/yesac/Schmidt/20260319_test_CORONA/input/")
    chip_cfg_test = ChipConfig(chip_size=512,
                               rand_offset_max=128,
                               nodata_max_fraction=0.25)
    output_dir_pos_test = Path("/Users/yesac/Schmidt/ODEON/dev_testing/pos_chip_test2/")
    output_dir_neg_test = Path("/Users/yesac/Schmidt/ODEON/dev_testing/neg_chip_test2/")
    prepared_out_dir_test = Path("/Users/yesac/Schmidt/ODEON/dev_testing/prepared_test2/")

    neg_cfg_test = NegSamplingConfig(
        neg_count=100,
        min_distance_px=1000,
        hard_negative_gjson_path=None,
    )
    split_cfg_test = SplitConfig(
        train_ratio=0.7,
        val_ratio=0.2,
        stratify_by_class=True,
        random_seed=42,
    )

    # Load data
    images_src_test = read_all_images(images_src_dir_test)
    labels_gdf_test = read_geojson(label_path_test)
    classes_test = parse_classes_file(classes_def_test)

    # Generate pos and neg chips
    print("--- Generating positive chips ---")
    pos_chips_test = extract_positive_chips(
        labels_gdf=labels_gdf_test,
        images_src=images_src_test,
        chip_cfg=chip_cfg_test,
        pos_output_dir=output_dir_pos_test,
        model_type="yolo",
    )
    print(f"Created {len(pos_chips_test)} positive chips.")

    pos_centers_test = [(c.center_geo[0], c.center_geo[1]) for c in pos_chips_test]

    print("\n--- Generating negative chips ---")
    neg_chips_test = extract_neg_centers(
        neg_cfg=neg_cfg_test,
        images_src=images_src_test,
        chip_cfg=chip_cfg_test,
        neg_output_dir=output_dir_neg_test,
        pos_centers=pos_centers_test,
    )
    print(f"Created {len(neg_chips_test)} negative chips.")

    all_chips_test: list[Chip] = pos_chips_test + neg_chips_test
    print(f"\nTotal chips: {len(all_chips_test)} ({len(pos_chips_test)} pos, {len(neg_chips_test)} neg)")

    # --- Test 1: organize_prepared_dirs ---
    print("\n--- Test 1: organize_prepared_dirs ---")
    prepared_dir = create_prepared_dirs(prepared_out_dir_test)
    print(f"Created directory structure at: {prepared_dir}")
    for split in ("train", "val", "test"):
        for sub in ("images", "labels", "masks"):
            p = prepared_dir / split / sub
            print(f"  {'OK' if p.is_dir() else 'MISSING'}: {p}")

    # --- Test 2: split_dataset ---
    print("\n--- Test 2: split_dataset (stratified) ---")
    split_chips_test = split_dataset(all_chips_test, split_cfg_test)

    split_counts = Counter(c.data_split for c in split_chips_test)
    print(f"Split totals: {dict(split_counts)}")

    # Show per-class breakdown
    class_split_counts: dict[str, Counter] = defaultdict(Counter)
    for chip in split_chips_test:
        key = _class_key(chip)
        class_split_counts[key][chip.data_split] += 1
    for key in sorted(class_split_counts):
        print(f"  class '{key}': {dict(class_split_counts[key])}")

    # --- Test 3: format_yolo ---
    print("\n--- Test 3: format_yolo ---")
    format_yolo(split_chips_test, prepared_dir)

    for split in ("train", "val", "test"):
        img_count = len(list((prepared_dir / split / "images").glob("*.png")))
        lbl_count = len(list((prepared_dir / split / "labels").glob("*.txt")))
        print(f"  {split}: {img_count} images, {lbl_count} labels")

    # Spot-check: print first label file content for a positive chip
    for chip in split_chips_test:
        if isinstance(chip, PosChip):
            lbl_path = prepared_dir / chip.data_split / "labels" / f"{chip.chip_id}.txt"
            print(f"  Sample pos label ({chip.chip_id}): {lbl_path.read_text().strip()[:120]}")
            break

    # Spot-check: confirm a negative chip has an empty label file
    for chip in split_chips_test:
        if isinstance(chip, NegChip):
            lbl_path = prepared_dir / chip.data_split / "labels" / f"{chip.chip_id}.txt"
            content = lbl_path.read_text()
            print(f"  Sample neg label ({chip.chip_id}): {'<empty>' if content == '' else content.strip()[:120]}")
            break

    # --- Test 4: write_data_yaml ---
    print("\n--- Test 4: write_data_yaml ---")
    yaml_path = write_data_yaml(
        prepared_out_dir=prepared_dir,
        classes=classes_test,
        train_path=prepared_dir / "train" / "images",
        val_path=prepared_dir / "val" / "images",
        test_path=prepared_dir / "test" / "images",
    )
    print(f"data.yaml written to: {yaml_path}")
    print(f"Contents:\n{yaml_path.read_text()}")