"""
Negative chip sampling
Author: Casey Shi
"""

from config import *
import numpy as np
from scipy.spatial import KDTree
from rasterio.transform import array_bounds

from tiling.generator import generate_chip, save_chip
from data_io.vector import read_geojson
from utils.geo import get_pixel_size


def sample_neg_centers(
        images_src: list[ImageMeta],
        pos_centers: list[tuple[float, float]],
        min_distance_px,
        chip_size_px: int,
        count: int = 1000,
        max_attempts_per_point: int = 50,
        seed: int = 42,
) -> list[tuple[float, float]]:
    """
    Randomly samples geographic points that are at least min_distance_px from any positive examples.
    Keeps sampling until `count` valid points are collected.
    Gives up on a single point after max_attempts_per_point consecutive rejections.
    Sample within the union of all image bounds.
    """
    if not images_src:
        return []

    # Compute union of all image bounds
    all_minx = min(img.bounds[0] for img in images_src)
    all_miny = min(img.bounds[1] for img in images_src)
    all_maxx = max(img.bounds[2] for img in images_src)
    all_maxy = max(img.bounds[3] for img in images_src)

    # Use average pixel size across images to convert min_distance_px to geo units
    pixel_sizes = [get_pixel_size(img) for img in images_src]
    avg_pixel_size = np.mean([abs(ps[0]) for ps in pixel_sizes])
    min_distance_geo = min_distance_px * avg_pixel_size
    half_chip_geo = (chip_size_px / 2) * avg_pixel_size

    # Inset bounds so chips don't extend beyond image edges
    sample_minx = all_minx + half_chip_geo
    sample_miny = all_miny + half_chip_geo
    sample_maxx = all_maxx - half_chip_geo
    sample_maxy = all_maxy - half_chip_geo

    if sample_minx >= sample_maxx or sample_miny >= sample_maxy:
        return []

    # Build KDTree from positive centers for fast distance queries
    if pos_centers:
        pos_tree = KDTree(np.array(pos_centers))
    else:
        pos_tree = None

    rng = np.random.default_rng(seed)
    neg_centers = []
    consecutive_failures = 0

    while len(neg_centers) < count:
        x = rng.uniform(sample_minx, sample_maxx)
        y = rng.uniform(sample_miny, sample_maxy)
        pt = (x, y)

        if pos_tree is not None:
            dist, _ = pos_tree.query(pt)
            if dist < min_distance_geo:
                consecutive_failures += 1
                if consecutive_failures >= max_attempts_per_point:
                    print(f"Warning: could only sample {len(neg_centers)}/{count} negative centers "
                          f"({consecutive_failures} consecutive rejections). "
                          f"Consider reducing min_distance_px ({min_distance_px}).")
                    break
                continue

        neg_centers.append(pt)
        consecutive_failures = 0

    return neg_centers


def load_neg_centers(
        path_neg_points: Path
) -> list[tuple[float, float]]:
    """
    Reads optional GeoJSON of user-defined negative points and returns list of centroids.
    """
    if path_neg_points is None or not path_neg_points.exists():
        print("No user-defined negative examples added.")
        return []

    gdf = read_geojson(path_neg_points)
    centers = []
    for geom in gdf.geometry:
        if geom is not None and not geom.is_empty:
            centers.append((geom.centroid.x, geom.centroid.y))
    return centers


def extract_neg_centers(neg_cfg: NegSamplingConfig,
                        images_src: list[ImageMeta],
                        chip_cfg: ChipConfig,
                        neg_output_dir: Path,
                        pos_centers: list[tuple[float, float]],
                        seed: int = 42,
                        ) -> list[NegChip]:
    """
    Reads negative chip sampling configuration, calls sample_neg_centers and load_neg_centers to create a total of neg_count neg centers.
    For each negative centroid, call generate_chip, save chips to neg_out_dir, and generate a list of NegChip objects.
    """
    neg_output_dir = Path(neg_output_dir)
    neg_output_dir.mkdir(parents=True, exist_ok=True)

    # Load hard negatives from user-defined GeoJSON
    hard_neg_centers = []
    if neg_cfg.hard_negative_gjson_path is not None:
        hard_neg_centers = load_neg_centers(neg_cfg.hard_negative_gjson_path)
    neg_cfg.hard_negative_count = len(hard_neg_centers)

    # Use average pixel size for distance calculations
    pixel_sizes = [get_pixel_size(img) for img in images_src]
    avg_pixel_size = np.mean([abs(ps[0]) for ps in pixel_sizes])

    # Build KDTree from positive centers for nearest-distance lookup
    pos_tree = KDTree(np.array(pos_centers)) if pos_centers else None

    neg_chips: list[NegChip] = []
    idx = 0

    # --- Phase 1: hard negatives from user-defined GeoJSON ---
    for center_geo in hard_neg_centers:
        chip_result = generate_chip(
            center_geo=center_geo,
            chip_size_px=chip_cfg.chip_size,
            images=images_src,
            nodata_max_fraction=chip_cfg.nodata_max_fraction,
            offset_px=(0, 0),
        )
        if chip_result is None:
            continue

        idx += 1
        chip_array, chip_transform, best_image = chip_result
        minx, miny, maxx, maxy = array_bounds(
            chip_cfg.chip_size, chip_cfg.chip_size, chip_transform,
        )
        chip_center_geo = ((minx + maxx) / 2.0, (miny + maxy) / 2.0)

        chip_id = f"neg_{idx:05d}"
        chip_path = neg_output_dir / f"{chip_id}.tif"
        save_chip(chip_array, chip_transform, best_image.crs_epsg, chip_path)

        if pos_tree is not None:
            dist_geo, _ = pos_tree.query(chip_center_geo)
            distance_to_nearest_pos_px = dist_geo / avg_pixel_size
        else:
            distance_to_nearest_pos_px = 0.0

        neg_chips.append(
            NegChip(
                chip_id=chip_id,
                chip_path=chip_path,
                center_geo=chip_center_geo,
                chip_size=chip_cfg.chip_size,
                crs_epsg=best_image.crs_epsg,
                source_image=best_image.path,
                distance_to_nearest_pos_px=distance_to_nearest_pos_px,
                is_hard_negative=True,
            )
        )

    # --- Phase 2: random negatives, keep sampling until we hit neg_count ---
    random_target = max(0, neg_cfg.neg_count - len(neg_chips))
    random_created = 0
    consecutive_chip_failures = 0
    max_chip_failures = 200  # safety valve to avoid infinite loop
    sample_call = 0           # always increments so seed varies even on failure

    while random_created < random_target:
        # Sample one valid negative center
        candidates = sample_neg_centers(
            images_src=images_src,
            pos_centers=pos_centers,
            min_distance_px=neg_cfg.min_distance_px,
            chip_size_px=chip_cfg.chip_size,
            count=1,
            seed=seed + sample_call,  # vary seed per attempt (not per success)
        )
        sample_call += 1

        if not candidates:
            print(f"Warning: sample_neg_centers could not find any valid point. Stopping.")
            break

        center_geo = candidates[0]
        chip_result = generate_chip(
            center_geo=center_geo,
            chip_size_px=chip_cfg.chip_size,
            images=images_src,
            nodata_max_fraction=chip_cfg.nodata_max_fraction,
            offset_px=(0, 0),
        )
        if chip_result is None:
            consecutive_chip_failures += 1
            if consecutive_chip_failures >= max_chip_failures:
                print(f"Warning: {max_chip_failures} consecutive chip generation failures. "
                      f"Created {len(neg_chips)}/{neg_cfg.neg_count} negative chips.")
                break
            continue

        consecutive_chip_failures = 0
        idx += 1
        random_created += 1

        chip_array, chip_transform, best_image = chip_result
        minx, miny, maxx, maxy = array_bounds(
            chip_cfg.chip_size, chip_cfg.chip_size, chip_transform,
        )
        chip_center_geo = ((minx + maxx) / 2.0, (miny + maxy) / 2.0)

        chip_id = f"neg_{idx:05d}"
        chip_path = neg_output_dir / f"{chip_id}.tif"
        save_chip(chip_array, chip_transform, best_image.crs_epsg, chip_path)

        if pos_tree is not None:
            dist_geo, _ = pos_tree.query(chip_center_geo)
            distance_to_nearest_pos_px = dist_geo / avg_pixel_size
        else:
            distance_to_nearest_pos_px = 0.0

        neg_chips.append(
            NegChip(
                chip_id=chip_id,
                chip_path=chip_path,
                center_geo=chip_center_geo,
                chip_size=chip_cfg.chip_size,
                crs_epsg=best_image.crs_epsg,
                source_image=best_image.path,
                distance_to_nearest_pos_px=distance_to_nearest_pos_px,
                is_hard_negative=False,
            )
        )

    return neg_chips

# python tiling/negative.py testing
if __name__ == "__main__":

    from data_io.raster import read_all_images
    from data_io.vector import read_geojson

    # User-defined data
    label_path_test = Path("/Users/yesac/Schmidt/ODEON/dev_testing/labels_03191600.geojson")
    classes_def_test = Path("/Users/yesac/Schmidt/Outputs/20260316_2CORONA/training_data/classes.txt")
    images_src_dir_test = Path("/Users/yesac/Schmidt/20260319_test_CORONA/input/")
    chip_cfg_test = ChipConfig(chip_size=512,
                               rand_offset_max=128,
                               nodata_max_fraction=0.25)
    output_dir_neg_test = Path("/Users/yesac/Schmidt/ODEON/dev_testing/neg_chip_test/")
    neg_cfg_test = NegSamplingConfig(
        neg_count=100,
        min_distance_px=1000,
        hard_negative_gjson_path=None,
    )

    # Load images and labels
    images_src_test = read_all_images(images_src_dir_test)
    labels_gdf_test = read_geojson(label_path_test)

    # Extract positive centroids to use as exclusion zones
    pos_centers_test = []
    for geom in labels_gdf_test.geometry:
        if geom is not None and not geom.is_empty:
            pos_centers_test.append((geom.centroid.x, geom.centroid.y))
    print(f"Loaded {len(pos_centers_test)} positive centers from labels.")

    # --- Test 1: sample_neg_centers ---
    print("\n--- Test 1: sample_neg_centers ---")
    sampled = sample_neg_centers(
        images_src=images_src_test,
        pos_centers=pos_centers_test,
        min_distance_px=neg_cfg_test.min_distance_px,
        chip_size_px=chip_cfg_test.chip_size,
        count=neg_cfg_test.neg_count,
    )
    print(f"Sampled {len(sampled)} candidate negative centers.")
    for pt in sampled[:5]:
        print(f"  ({pt[0]:.6f}, {pt[1]:.6f})")

    # --- Test 2: load_neg_centers (no file) ---
    print("\n--- Test 2: load_neg_centers (no file) ---")
    hard_negs = load_neg_centers(None)
    print(f"Hard negatives loaded: {len(hard_negs)}")

    # --- Test 3: extract_neg_centers ---
    print("\n--- Test 3: extract_neg_centers ---")
    neg_chips_test = extract_neg_centers(
        neg_cfg=neg_cfg_test,
        images_src=images_src_test,
        chip_cfg=chip_cfg_test,
        neg_output_dir=output_dir_neg_test,
        pos_centers=pos_centers_test,
    )

    print(f"Created {len(neg_chips_test)} negative chips.")
    for neg_chip in neg_chips_test[:5]:
        print(f"  {neg_chip.chip_id} | dist_to_pos: {neg_chip.distance_to_nearest_pos_px:.1f} px | hard: {neg_chip.is_hard_negative} | src: {neg_chip.source_image.name}")