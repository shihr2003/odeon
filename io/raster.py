"""
Handles all GeoTiff reading. Supports 1-band grayscale and multi-band RGB.
These functions turn meter- and degree-based projection to pixel (col, row).
Casey Shi
"""
from config import *
import rasterio

def read_image_meta(img_path: Path) -> ImageMeta:
    """
    Open a .tif with rasterio, populate ImageMeta
    (width, height, bands, dtype, crs, nodata_value, bounds).
    """
    pass

def read_all_images(input_dir: Path) -> List[ImageMeta]:
    """
    Glob input_dir/*.tif, call read_image_meta for each file.
    Raise exception if no file is found.
    """
    pass

def save_raster(window: rasterio.windows.Window, out_path: Path):
    """
    Saves a given raster window to out_path, mostly for chips.
    """
    pass