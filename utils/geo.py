"""
CRS helpers and coordinate conversions (workflow uses pixel instead of meters or degrees).
Casey Shi
"""

def check_crs_match(epsg_a: int, epsg_b: int) -> bool:
    """Checks if two EPSG codes match."""
    return epsg_a == epsg_b

# utils/geo.py
from config import *
from data_io.raster import *
from data_io.vector import *
if __name__ == '__main__':
    raster_path = Path("/Users/yesac/Schmidt/Outputs/20260316_2CORONA/input/ds1105-1025df056.tif")
    vector_path = Path("/Users/yesac/Schmidt/Outputs/20260316_2CORONA/training_data/labels.geojson")
    raster_meta = read_image_meta(raster_path)
    vector = read_geojson(vector_path)
    print(check_crs_match(raster_meta.crs_epsg, vector.crs.to_epsg()))