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
    nodata_max_fraction: float = 0.1,
    offset_fraction: float = 0.25,
) -> Optional[tuple[np.ndarray, Affine, ImageMeta]]:
    """
    Given a geographic center (x, y), apply random offset (up to the fraction defined), compute chip bounds.
    Call find_best_image_for_chips, read the window, and if best image is different from ref image, compute new bounds.
    Note that the pixel resolution for different images might be different.
    Return: (pixel, transform, best_image) or None if no valid source image is found.
    """

    center_x, center_y = center_geo

    reference_image = None
    for image in images:
        minx, miny, maxx, maxy = image.bounds
        if minx <= center_x <= maxx and miny <= center_y <= maxy:
            reference_image = image
            break

    if reference_image is None:
        return None

    ref_pixel_size = get_pixel_size(reference_image)
    max_offset_px = int(chip_size_px * offset_fraction)
    offset_x_px = np.random.randint(-max_offset_px, max_offset_px) if max_offset_px > 0 else 0
    offset_y_px = np.random.randint(-max_offset_px, max_offset_px) if max_offset_px > 0 else 0

    center_x += offset_x_px * ref_pixel_size[0]
    center_y += offset_y_px * ref_pixel_size[1]
    adjusted_center = (center_x, center_y)

    ref_bounds = compute_chip_bounds(adjusted_center, chip_size_px, ref_pixel_size)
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

    return chip_array, chip_transform, best_image