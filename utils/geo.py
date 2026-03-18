"""
CRS helpers and coordinate conversions (workflow uses pixel instead of meters or degrees).
Casey Shi
"""

def check_crs_match(epsg_a: int, epsg_b: int) -> bool:
    """Checks if two EPSG codes match."""
    return epsg_a == epsg_b