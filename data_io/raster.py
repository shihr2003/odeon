"""
Handles all GeoTiff reading. Supports 1-band grayscale (converted to 3-band) and multi-band RGB.
These functions turn meter- and degree-based projection to pixel (col, row).
Casey Shi

TO DO:  Add normalization to uint8.
        Expand supported formats for read_all_images().
"""
from config import *
import rasterio

def read_image_meta(img_path: Path) -> ImageMeta:
    """
    Open a .tif with rasterio, populate ImageMeta
    (width, height, bands, dtype, crs, nodata_value, bounds).
    """
    if not img_path.exists():
        raise FileNotFoundError(f"Raster file not found.")

    with rasterio.open(img_path) as src:
        if src.crs is None or src.crs.to_epsg() is None:
            raise ValueError(f"Check if raster has no EPSG CRS.")

        bounds = src.bounds
        return ImageMeta(
            path=img_path,
            width=src.width,
            height=src.height,
            bands=src.count,
            dtype=src.dtypes[0],
            crs_epsg=src.crs.to_epsg(),
            nodata_value=src.nodata,
            bounds=(bounds.left, bounds.bottom, bounds.right, bounds.top),
        )

def read_all_images(input_dir: Path) -> List[ImageMeta]:
    """
    Glob input_dir/*.tif, call read_image_meta for each file.
    Raise exception if no file is found.
    """
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found.")

    image_paths = sorted(input_dir.glob("*.tif"))
    print(f"Found {len(image_paths)} images.")
    if not image_paths:
        raise FileNotFoundError(f"No .tif files found in: {input_dir}")

    return [read_image_meta(image_path) for image_path in image_paths]

# data_io/raster.py testing
if __name__ == "__main__":
    imgs_dir = Path("/Users/yesac/Schmidt/Outputs/20260316_2CORONA/input")
    meta_list = read_all_images(imgs_dir)
    print(meta_list)