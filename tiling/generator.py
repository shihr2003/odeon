"""
The core chipping function used by both positive and negative tile creation.
author: Casey Shi
"""
from config import *
import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import from_bounds

from tiling.checks import compute_nodata_fraction, find_best_img_for_chip
from utils.geo import get_pixel_size

def generate_chip(
    center_geo: tuple[float, float],
    chip_size_px: int,
    images: List[ImageMeta],
    nodata_max_fraction: float = 0.1,
    offset_fraction: float = 0.25,
) -> Optional[tuple[np.ndarray, Affine, ImageMeta]]:

    center_x, center_y = center_geo

    reference_image = None
    for image in images:
        minx, miny, maxx, maxy = image.bounds
        if minx <= center_x <= maxx and miny <= center_y <= maxy:
            reference_image = image
            break

    if reference_image is None:
        return None

    res_x, res_y = get_pixel_size(reference_image)
    max_offset_px = int(chip_size_px * offset_fraction)
    offset_x_px = np.random.randint(-max_offset_px, max_offset_px + 1) if max_offset_px > 0 else 0
    offset_y_px = np.random.randint(-max_offset_px, max_offset_px + 1) if max_offset_px > 0 else 0

    center_x += offset_x_px * res_x
    center_y += offset_y_px * res_y

    half_width = (chip_size_px * res_x) / 2
    half_height = (chip_size_px * res_y) / 2
    chip_bounds = (
        center_x - half_width,
        center_y - half_height,
        center_x + half_width,
        center_y + half_height,
    )

    best_image = find_best_img_for_chip(chip_bounds, images)
    if best_image is None:
        return None

    with rasterio.open(best_image.path) as src:
        window = from_bounds(*chip_bounds, transform=src.transform)
        window = window.round_offsets().round_lengths()
        chip_array = src.read(window=window)
        chip_transform = src.window_transform(window)

    if chip_array.shape[1:] != (chip_size_px, chip_size_px):
        return None

    nodata_fraction = compute_nodata_fraction(chip_array, best_image.nodata_value)
    if nodata_fraction > nodata_max_fraction:
        return None

    return chip_array, chip_transform, best_image

