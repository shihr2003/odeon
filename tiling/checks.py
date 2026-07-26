"""
Contains helper function for generating chips (both positives and negatives).
Author: Casey Shi
"""

from config import *
import numpy as np
import rasterio
from rasterio.windows import from_bounds

def compute_nodata_fraction(chip_array: np.ndarray, nodata_value: float) -> float:
    """computes the fraction of pixels in a given grayscale image that are equal to nodata_value or zero"""
    if nodata_value is None:
        nodata_value = 0

    if chip_array.ndim == 3:
        nodata_mask = np.all(chip_array == nodata_value, axis=0)
    else:
        raise ValueError("chip_array must have shape (C, H, W)")

    return float(nodata_mask.mean())

def image_covers_bounds(image: ImageMeta, bounds: tuple) -> bool:
    """True if `image` fully contains the (minx, miny, maxx, maxy) window."""
    minx, miny, maxx, maxy = bounds
    im_minx, im_miny, im_maxx, im_maxy = image.bounds
    return im_minx <= minx and im_miny <= miny and maxx <= im_maxx and maxy <= im_maxy

def find_best_img_for_chip(chip_bounds: tuple, images: list[ImageMeta]) -> Optional[ImageMeta]:
    """
    Among all loaded images, first find those that contain the geographic center of the chip region.
    Then, find the image where the chip region has the lowest nodata fraction by calling compute_nodata_fraction().
    This handles the case where a polygon falls in nodata of one image but is preserved in another.
    Returns None if no suitable image was found, otherwise returns the best image for chip generation.
    """
    minx, miny, maxx, maxy = chip_bounds
    center_x = (minx + maxx) / 2
    center_y = (miny + maxy) / 2

    candidate_images = []
    for image in images:
        img_minx, img_miny, img_maxx, img_maxy = image.bounds
        if img_minx <= center_x <= img_maxx and img_miny <= center_y <= img_maxy:
            candidate_images.append(image)

    if not candidate_images:
        return None

    best_image = None
    lowest_nodata_fraction = float("inf")

    for image in candidate_images:
        img_minx, img_miny, img_maxx, img_maxy = image.bounds
        if not (img_minx <= minx and miny >= img_miny and maxx <= img_maxx and maxy <= img_maxy):
            continue

        with rasterio.open(image.path) as src:
            window = from_bounds(minx, miny, maxx, maxy, src.transform)
            window_array = src.read(window=window)

        nodata_fraction = compute_nodata_fraction(window_array, image.nodata_value)
        if nodata_fraction < lowest_nodata_fraction:
            lowest_nodata_fraction = nodata_fraction
            best_image = image

    return best_image

# tiling/checks.py
if __name__ == "__main__":
    chip_path = Path("/Users/yesac/Schmidt/ODEON/dev_testing/ds1105-1025df057_pos_00084.png")
    chip = rasterio.open(chip_path).read()
    print(chip.shape)
    print(compute_nodata_fraction(chip, 0))