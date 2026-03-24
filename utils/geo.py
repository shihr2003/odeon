"""
CRS helpers and coordinate conversions (workflow uses pixel instead of meters or degrees).
Casey Shi
"""
from config import ImageMeta
import numpy as np

def check_crs_match(epsg_a: int, epsg_b: int) -> bool:
    """Checks if two EPSG codes match."""
    return epsg_a == epsg_b

def get_pixel_size(img_meta: ImageMeta) -> tuple[float, float]:
    """Returns (res_x, res_y) in CRS units from the raster's transform."""
    if img_meta.width <= 0 or img_meta.height <= 0:
        raise ValueError("Image width and height must be positive.")

    minx, miny, maxx, maxy = img_meta.bounds
    res_x = (maxx - minx) / img_meta.width
    res_y = (maxy - miny) / img_meta.height
    return res_x, res_y

def compute_chip_bounds(
    center_geo: tuple[float, float],
    chip_size_px: int,
    pixel_size_px: tuple[float, float]
) -> tuple[float, float, float, float]:
    """Return (minx, miny, maxx, maxy) for a chip centered at center_geo."""

    center_x, center_y = center_geo
    res_x, res_y = pixel_size_px

    half_width = (chip_size_px * res_x) / 2
    half_height = (chip_size_px * res_y) / 2

    return (
        center_x - half_width,
        center_y - half_height,
        center_x + half_width,
        center_y + half_height,
    )

def normalize_to_rgb(chip_array: np.ndarray) -> np.ndarray:
    """
    Ensures chip_array has exactly 3 bands (C, H, W).
    - 1 band:  duplicate to 3
    - 2 bands: duplicate first band, then stack with second
    - 3 bands: pass through
    - >3 bands: take first 3
    """
    bands = chip_array.shape[0]
    if bands == 3:
        return chip_array
    if bands == 1:
        return np.repeat(chip_array, 3, axis=0)
    if bands == 2:
        return np.concatenate([chip_array[0:1]] * 2 + [chip_array[1:2]], axis=0)
    return chip_array[:3]

# utils/geo.py
from data_io.raster import *
from data_io.vector import *
if __name__ == '__main__':
    raster_path = Path("/Users/yesac/Schmidt/Outputs/20260316_2CORONA/input/ds1105-1025df056.tif")
    vector_path = Path("/Users/yesac/Schmidt/Outputs/20260316_2CORONA/training_data/labels.geojson")
    raster_meta = read_image_meta(raster_path)
    vector = read_geojson(vector_path)
    pixel_size_test = get_pixel_size(raster_meta)
    print(check_crs_match(raster_meta.crs_epsg, vector.crs.to_epsg()))
    print(f"The resolution of the image in CRS EPSG:{ImageMeta.crs_epsg} is {pixel_size_test}")
    center_geo_test = [36.47646,41.31181]
    chip_size_px_test = 512
    chip_bounds_test = compute_chip_bounds(center_geo_test, chip_size_px_test, pixel_size_test)
    print(f"For a random point {center_geo_test}, a {chip_size_px_test} by {chip_size_px_test}px chip is defined by {chip_bounds_test}!")
