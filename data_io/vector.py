"""
Handles GeoJSON vector labels and the classes.txt definition file.
Casey Shi
"""

from config import *
import geopandas as gpd

def read_geojson(geojson_path: Path) -> gpd.GeoDataFrame:
    """
    reads geojson file with geopandas, raising errors if geojson is missing or empty.
    """
    if not geojson_path.exists():
        raise FileNotFoundError(f"GeoJSON file not found: {geojson_path}")

    geojson = gpd.read_file(geojson_path)

    if geojson.empty:
        raise ValueError(f"GeoJSON file is empty: {geojson_path}")

    return geojson

def save_geojson(geojson: gpd.GeoDataFrame, out_path: Path) -> None:
    if geojson.empty:
        raise ValueError("Cannot save an empty GeoDataFrame.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    geojson.to_file(out_path, driver="GeoJSON")

def reproject_to_crs(vector_gdf: gpd.GeoDataFrame, target_epsg: int) -> gpd.GeoDataFrame:
    """
    reprojects vector data to match a raster's CRS.
    """
    if vector_gdf.crs is None:
        raise ValueError("Input GeoDataFrame has no CRS defined.")

    current_epsg = vector_gdf.crs.to_epsg()
    if current_epsg == target_epsg:
        return vector_gdf.copy()

    return vector_gdf.to_crs(epsg=target_epsg)

def polygons_to_bboxes(polygons: gpd.GeoDataFrame) -> list[tuple[int, float, float, float, float]]:
    """
    Because polygon labels may be irregular, convert them to bounding boxes with
    (class, x_min, y_min, x_max, y_max).
    class must present.
    """
    if "class" not in polygons.columns:
        raise KeyError("GeoDataFrame must contain a 'class' column.")

    bboxes = []

    for _, row in polygons.iterrows():
        geometry = row["geometry"]
        if geometry is None or geometry.is_empty:
            continue

        minx, miny, maxx, maxy = geometry.bounds
        bboxes.append((int(row["class"]), minx, miny, maxx, maxy))

    return bboxes

def parse_classes_file(classes_path: Path) -> list[ClassDef]:
    """
    Given the user's input classes.txt (format: 0 Fort\n1 Mound\n2 Road\n...), returns list of ClassDef.
    """
    if not classes_path.exists():
        raise FileNotFoundError(f"Classes file not found: {classes_path}")

    classes: list[ClassDef] = []

    with classes_path.open() as classes_file:
        for raw_line in classes_file:
            line = raw_line.rstrip(" \n")           # Remove trailing newline and space
            if not line.strip():
                continue

            first_space = line.find(" ")
            class_id = int(line[:first_space])
            class_name = line[first_space + 1 :]
            classes.append(ClassDef(class_id=class_id, class_name=class_name))

    return classes

# data_io/vector.py testing
if __name__ == "__main__":
    labels_input = Path("/Users/yesac/Schmidt/Outputs/20260316_2CORONA/training_data/labels.geojson")
    labels_vector = read_geojson(labels_input)
    print(labels_vector[:5])
    print(polygons_to_bboxes(labels_vector)[:5])
    classes_input = Path("/Users/yesac/Schmidt/ODEON/dev_testing/classes_dev.txt")
    classes_test = parse_classes_file(classes_input)
    print(classes_test)