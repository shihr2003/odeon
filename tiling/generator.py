"""
The core chipping function used by both positive and negative tile creation.
author: Casey Shi
"""
from config import *
import numpy as np
import rasterio
from rasterio.transform import Affine

from tiling.checks import *
from utils.geo import *

def generate_chip(
    center_geo: tuple[float, float],
    chip_size_px: int,
    images: List[ImageMeta],
    nodata_max_fraction: float = 0.25,
    offset_px: tuple[int, int] = (0, 0),                    # offset randomization will be done outside the function
    preferred_image: Optional[ImageMeta] = None,
) -> Optional[tuple[np.ndarray, Affine, ImageMeta]]:
    """
    Given a geographic center (x, y), apply random offset (up to the fraction defined), compute chip bounds.
    Call find_best_image_for_chips, read the window, and if best image is different from ref image, compute new bounds.
    Note that the pixel resolution for different images might be different.

    If `preferred_image` is given (the raster a label was digitized on) and it
    contains the center / covers the chip window, the chip is cut from it rather
    than from the lowest-nodata image. This keeps chips aligned to the image the
    feature was drawn on, which matters when overlapping rasters are slightly
    misregistered. Falls back to the usual best-image search otherwise.

    Return: (pixel, transform, best_image) or None if no valid source image is found.
    """

    center_x, center_y = center_geo

    # Reference image sets the pixel size used to place the offset & bounds.
    # Prefer the label's own source image so both are computed on its grid.
    reference_image = None
    if preferred_image is not None:
        minx, miny, maxx, maxy = preferred_image.bounds
        if minx <= center_x <= maxx and miny <= center_y <= maxy:
            reference_image = preferred_image
    if reference_image is None:
        for image in images:
            minx, miny, maxx, maxy = image.bounds
            if minx <= center_x <= maxx and miny <= center_y <= maxy:
                reference_image = image
                break

    if reference_image is None:
        return None

    ref_pixel_size = get_pixel_size(reference_image)
    offset_x_px, offset_y_px = offset_px

    center_x += offset_x_px * ref_pixel_size[0]
    center_y += offset_y_px * ref_pixel_size[1]
    adjusted_center = (center_x, center_y)

    ref_bounds = compute_chip_bounds(adjusted_center, chip_size_px, ref_pixel_size)

    # Cut from the label's source image when it covers the window; else fall
    # back to the lowest-nodata covering image.
    best_image = None
    if preferred_image is not None and image_covers_bounds(preferred_image, ref_bounds):
        best_image = preferred_image
    if best_image is None:
        best_image = find_best_img_for_chip(ref_bounds, images)
    if best_image is None:
        return None

    best_pixel_size = get_pixel_size(best_image)
    chip_bounds = compute_chip_bounds(adjusted_center, chip_size_px, best_pixel_size)

    with rasterio.open(best_image.path) as src:
        window = from_bounds(*chip_bounds, transform=src.transform)
        window = window.round_offsets().round_lengths()
        chip_array = src.read(window=window)
        chip_transform = src.window_transform(window)

    # nodata filter
    nodata_fraction = compute_nodata_fraction(chip_array, best_image.nodata_value)
    if nodata_fraction > nodata_max_fraction:
        return None

    chip_array = normalize_to_rgb(chip_array)
    return chip_array, chip_transform, best_image

def save_chip(
    chip_array: np.ndarray,
    chip_transform: Affine,
    crs_epsg: int,
    out_path: Path,
) -> None:
    """Write a chip to GeoTIFF using rasterio."""
    if chip_array.ndim != 3:
        raise ValueError("chip_array must have shape (C, H, W).")

    bands, height, width = chip_array.shape
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=bands,
        dtype=chip_array.dtype,
        crs=f"EPSG:{crs_epsg}",
        transform=chip_transform,
    ) as dst:
        dst.write(chip_array)

    return None

# tiling/generator.py testing
if __name__ == "__main__":
    import csv
    import random

    from data_io.raster import *

    imgs_dir = Path("/Users/yesac/Schmidt/Outputs/20260316_2CORONA/input")     # Contains multiple CORONA testing images
    out_path_testing = Path("/Users/yesac/Schmidt/ODEON/dev_testing/generator_test")
    centers_csv_testing = Path("/Users/yesac/Schmidt/ODEON/dev_testing/centroid_chips_512.csv")
    chip_size_px_testing = 512
    max_offset_px = 256

    images = read_all_images(imgs_dir)
    image_lookup = {image.path.name: image for image in images}
    out_path_testing.mkdir(parents=True, exist_ok=True)
    print(images)

    saved_count = 0
    skipped_count = 0

    with centers_csv_testing.open("r", encoding="utf-8", newline="") as centers_file:
        reader = csv.DictReader(centers_file)

        for idx, row in enumerate(reader, start=1):
            filename = row["filename"]
            center_geo = (float(row["lon"]), float(row["lat"]))

            if filename in image_lookup:
                ordered_images = [image_lookup[filename]] + [
                    image for image in images if image.path.name != filename
                ]
            else:
                ordered_images = images

            result = generate_chip(
                center_geo=center_geo,
                chip_size_px=chip_size_px_testing,
                images=ordered_images,
                nodata_max_fraction=0.25,
                offset_px=[random.randint(-max_offset_px, max_offset_px + 1), random.randint(-max_offset_px, max_offset_px + 1)]
            )

            if result is None:
                skipped_count += 1
                print(f"Skipped row {idx}: could not generate chip for {filename} at {center_geo}")
                continue

            chip_array, chip_transform, best_image = result
            chip_name = f"{Path(filename).stem}_chip_{idx:03d}.tif"
            chip_out_path = out_path_testing / chip_name
            save_chip(chip_array, chip_transform, best_image.crs_epsg, chip_out_path)

            saved_count += 1
            print(f"Saved {chip_out_path.name} from {best_image.path.name}")

    print(f"Finished testing: saved {saved_count} chips, skipped {skipped_count}.")