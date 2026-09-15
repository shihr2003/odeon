"""
Positive tile + label extraction
Author: Casey Shi
"""

from config import *
import geopandas as gpd
import numpy as np
from rasterio.transform import Affine, array_bounds
from shapely.geometry import box

from tiling.generator import *
from data_io import raster, vector

def clip_labels_to_chip(label_gdf: gpd.GeoDataFrame,
                        chip_bounds: tuple[float, float, float, float]
                        ) -> gpd.GeoDataFrame:
    """ Clip label geometries to chip bounds """
    chip_polygon = box(*chip_bounds)
    clipped = label_gdf[label_gdf.geometry.intersects(chip_polygon)].copy()
    if clipped.empty:
        return clipped

    clipped.geometry = clipped.geometry.intersection(chip_polygon)
    clipped = clipped[~clipped.geometry.is_empty].copy()
    return clipped

def _largest_polygon(geom):
    """Return the largest-area Polygon part of `geom`, or None if it has none."""
    kind = geom.geom_type
    if kind == "Polygon":
        return geom
    if kind in ("MultiPolygon", "GeometryCollection"):
        parts = [g for g in geom.geoms
                 if g.geom_type == "Polygon" and not g.is_empty]
        if parts:
            return max(parts, key=lambda g: g.area)
    return None


def _normalized_ring(geom, chip_transform: Affine, chip_size) -> list[float] | None:
    """
    Exterior ring of `geom` (largest part for multipart geometry) as a flat,
    normalized [x1, y1, ..., xn, yn] in pixel-fraction coords, clamped to [0, 1].
    Uses the same geo->pixel mapping as the bbox corners. Returns None when
    `geom` has no polygonal part (caller then falls back to the bbox corners).
    """
    polygon = _largest_polygon(geom)
    if polygon is None:
        return None
    coords = list(polygon.exterior.coords)
    if len(coords) > 1 and coords[0] == coords[-1]:
        coords = coords[:-1]                     # drop the closing duplicate vertex
    if len(coords) < 3:
        return None
    ring: list[float] = []
    for x, y, *_ in coords:                  # ignore any Z/M (3D GeoJSON coords)
        col, row = ~chip_transform * (x, y)
        ring.append(min(1.0, max(0.0, col / chip_size)))
        ring.append(min(1.0, max(0.0, row / chip_size)))
    return ring


def labels_to_yolo_bbox(label_gdf: gpd.GeoDataFrame,
                        chip_transform: Affine,
                        chip_size,
                        with_polygons: bool = False
                        ) -> tuple[list[tuple[int, float, float, float, float]],
                                   list[int], list[list[float]]]:
    """
    Converts polygons (clipped, hopefully) to normalized (class_id, x_c, y_c, w, h) bboxes in pixel-fraction coords.
    This is the YOLO format.
    Also returns the source-feature row index for each bbox (aligned lists), so
    boxes stay linked to their GeoJSON feature (and its attributes) downstream.
    When `with_polygons` is True, returns a third aligned list of normalized
    polygon rings (segmentation): the clipped geometry's exterior, or the bbox
    corners as a fallback for non-polygonal geometry so the list never desyncs
    from the bboxes. Empty list when `with_polygons` is False.
    """
    label_bboxes = []
    feature_ids = []
    label_polygons = []

    for fid, row in label_gdf.iterrows():
        geom = row["geometry"]
        if geom is None or geom.is_empty:
            continue

        minx, miny, maxx, maxy = geom.bounds
        col_min, row_min = ~chip_transform * (minx, maxy)
        col_max, row_max = ~chip_transform * (maxx, miny)

        col_min = max(0.0, min(float(chip_size), col_min))
        col_max = max(0.0, min(float(chip_size), col_max))
        row_min = max(0.0, min(float(chip_size), row_min))
        row_max = max(0.0, min(float(chip_size), row_max))

        if col_max <= col_min or row_max <= row_min:
            continue

        x_center = ((col_min + col_max) / 2.0) / chip_size
        y_center = ((row_min + row_max) / 2.0) / chip_size
        width = (col_max - col_min) / chip_size
        height = (row_max - row_min) / chip_size
        label_bboxes.append((int(row["class"]), x_center, y_center, width, height))
        feature_ids.append(int(fid))

        if with_polygons:
            ring = _normalized_ring(geom, chip_transform, chip_size)
            if ring is None:                    # keep alignment: use the bbox corners
                x0, x1 = x_center - width / 2, x_center + width / 2
                y0, y1 = y_center - height / 2, y_center + height / 2
                ring = [x0, y0, x1, y0, x1, y1, x0, y1]
            label_polygons.append(ring)

    return label_bboxes, feature_ids, label_polygons

def resolve_source_images(labels_gdf: gpd.GeoDataFrame,
                          images_src: List[ImageMeta],
                          source_image_column: Optional[str]
                          ) -> list[Optional[ImageMeta]]:
    """
    Map each label (by positional row index) to the ImageMeta it names in
    `source_image_column`, matched by raster filename (with or without
    extension, case-insensitive). Rows with no/blank/unmatched value get None
    (chip generation then falls back to the lowest-nodata image).
    """
    if not source_image_column or source_image_column not in labels_gdf.columns:
        return [None] * len(labels_gdf)

    lookup: dict[str, ImageMeta] = {}
    for image in images_src:
        lookup[image.path.name.lower()] = image
        lookup[image.path.stem.lower()] = image

    preferred: list[Optional[ImageMeta]] = []
    for value in labels_gdf[source_image_column].tolist():
        if value is None or (isinstance(value, float) and value != value):
            preferred.append(None)
            continue
        key = str(value).strip().lower()
        preferred.append(lookup.get(key) or lookup.get(Path(key).stem.lower())
                         if key else None)
    return preferred


# Core function
def extract_positive_chips(
        labels_gdf: gpd.GeoDataFrame,
        images_src: List[ImageMeta],
        chip_cfg: ChipConfig,
        pos_output_dir: Path,
        model_type: str = "yolo",
        source_image_column: Optional[str] = None,
) -> list[PosChip]:
    """
    For each labeled feature:
    compute centroid, add randomized offset,
    call generate_chip,
    clip label polygons to chip bounds by calling clip_labels_to_chip,
    compute label bboxes if needed (for yolo),
    save chip + metadata.
    Return: list of PosChips for all successfully created chips that contain archaeological features.
    """

    pos_output_dir = Path(pos_output_dir)
    pos_output_dir.mkdir(parents=True, exist_ok=True)
    pos_chips: list[PosChip] = []
    rng = np.random.default_rng(chip_cfg.random_seed)

    # Positional row index == feature_id everywhere downstream (manifest, MA stage)
    labels_gdf = labels_gdf.reset_index(drop=True)

    # Preferred source image per label (aligned to positional row index)
    preferred_images = resolve_source_images(labels_gdf, images_src, source_image_column)

    for idx, row in enumerate(labels_gdf.itertuples(index=False), start=1):
        geometry = row.geometry
        if geometry is None or geometry.is_empty:
            continue

        center_geo = (geometry.centroid.x, geometry.centroid.y)
        offset_px = (
            int(rng.integers(-chip_cfg.rand_offset_max, chip_cfg.rand_offset_max)),
            int(rng.integers(-chip_cfg.rand_offset_max, chip_cfg.rand_offset_max)),
        )

        chip_result = generate_chip(
            center_geo=center_geo,
            chip_size_px=chip_cfg.chip_size,
            images=images_src,
            nodata_max_fraction=chip_cfg.nodata_max_fraction,
            offset_px=offset_px,
            preferred_image=preferred_images[idx - 1],
        )
        if chip_result is None:
            continue

        chip_array, chip_transform, best_image = chip_result
        minx, miny, maxx, maxy = array_bounds(
            chip_cfg.chip_size,
            chip_cfg.chip_size,
            chip_transform,
        )
        chip_bounds = (minx, miny, maxx, maxy)

        # Clipping labels to chip bounds, if needed (not tested)
        clipped_labels = clip_labels_to_chip(labels_gdf, chip_bounds)
        if clipped_labels.empty:
            continue

        # Converting labels to different input kinds (only yolo is developed)
        label_bboxes = []
        label_feature_ids = []
        label_polygons_norm = []
        if model_type.lower() == "yolo":
            label_bboxes, label_feature_ids, label_polygons_norm = labels_to_yolo_bbox(
                clipped_labels, chip_transform, chip_cfg.chip_size,
                with_polygons=chip_cfg.save_polygons)
            if not label_bboxes:
                continue

        chip_id = f"pos_{idx:05d}"
        chip_path = pos_output_dir / f"{chip_id}.tif"
        save_chip(chip_array, chip_transform, best_image.crs_epsg, chip_path)

        pos_chips.append(
            PosChip(
                chip_id=chip_id,
                chip_path=chip_path,
                center_geo=((minx + maxx) / 2.0, (miny + maxy) / 2.0),
                chip_size=chip_cfg.chip_size,
                crs_epsg=best_image.crs_epsg,
                bounds=chip_bounds,
                source_image=best_image.path,
                label_polygons=list(clipped_labels.geometry),
                label_bboxes=label_bboxes,
                label_feature_ids=label_feature_ids,
                label_polygons_norm=label_polygons_norm,
                class_ids=sorted({int(class_id) for class_id in clipped_labels["class"].tolist()}),
            )
        )

    return pos_chips

# tiling/positive.py testing
if __name__ == "__main__":

    from data_io.raster import read_all_images
    from data_io.vector import parse_classes_file, read_geojson

    label_path_test = Path("/Users/yesac/Schmidt/ODEON/dev_testing/labels_03191600.geojson")
    classes_def_test = Path("/Users/yesac/Schmidt/Outputs/20260316_2CORONA/training_data/classes.txt")
    images_src_dir_test = Path("/Users/yesac/Schmidt/20260319_test_CORONA/input/")
    chip_cfg_test = ChipConfig(chip_size=512,
                               rand_offset_max=128,
                               nodata_max_fraction=0.25)
    output_dir_pos_test = Path("/Users/yesac/Schmidt/ODEON/dev_testing/pos_chip_test/")

    labels_gdf_test = read_geojson(label_path_test)
    images_src_test = read_all_images(images_src_dir_test)

    pos_chips_test = extract_positive_chips(
        labels_gdf=labels_gdf_test,
        images_src=images_src_test,
        chip_cfg=chip_cfg_test,
        pos_output_dir=output_dir_pos_test,
        model_type="yolo",
    )

    print(f"Created {len(pos_chips_test)} positive chips.")
    for pos_chip in pos_chips_test[:5]:
        print(pos_chip)