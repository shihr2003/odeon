"""
Saving geo-referenced prediction results
Author: Casey Shi
Date: Mar 24, 2026
"""

import numpy as np
import rasterio
import matplotlib.pyplot as plt
import shapely
from shapely.geometry import box
import geopandas as gpd

from config import *
from utils.geo import normalize_to_rgb
from data_io.vector import save_geojson


# Georeferencing predictions
def pred_to_geodf(predictions: list[PredictionResult],
                  crs_epsg: int) -> gpd.GeoDataFrame:
    """
    Convert PredictionResult list to a GeoDataFrame
    with Shapely Polygon geometries (from bboxes), class columns, and confidence.
    Predictions classified by the MA stage add one attr_<name> probability
    column per attribute.
    """
    records = []
    for p in predictions:
        record = {
            "pred_id": p.pred_id,
            "class_id": p.class_id,
            "class_name": p.class_name,
            "confidence": p.confidence,
            "geometry": bbox_to_polygon(p.bbox_geo),
        }
        if p.attributes:
            for name, prob in p.attributes.items():
                record[f"attr_{name}"] = round(float(prob), 4)
        records.append(record)
    return gpd.GeoDataFrame(records, crs=f"EPSG:{crs_epsg}")


def bbox_to_polygon(bbox: tuple[float, float, float, float]) -> shapely.geometry.Polygon:
    """
    Helper function to convert bounding box (xmin, ymin, xmax, ymax) to a Shapely polygon.
    """
    return box(*bbox)


# Saving results
def export_geojson(pred_gdf: gpd.GeoDataFrame,
                   path: Path) -> None:
    """Write GeoDataFrame to .geojson file."""
    save_geojson(pred_gdf, path)


def export_csv(pred_gdf: gpd.GeoDataFrame,
               path: Path) -> None:
    """Write GeoDataFrame to .csv file with columns: class_id, class_name, confidence, xmin, ymin, xmax, ymax."""
    df = pred_gdf.copy()
    df["xmin"] = df.geometry.bounds["minx"]
    df["ymin"] = df.geometry.bounds["miny"]
    df["xmax"] = df.geometry.bounds["maxx"]
    df["ymax"] = df.geometry.bounds["maxy"]
    df = df.drop(columns="geometry")

    columns = ["pred_id", "class_id", "class_name", "confidence", "xmin", "ymin", "xmax", "ymax"]
    columns += sorted(c for c in df.columns if c.startswith("attr_"))
    df = df[[c for c in columns if c in df.columns]]

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def visualization(imgs: ImageMeta,
                  pred_gdf: gpd.GeoDataFrame,
                  path: Path,
                  dpi: int = 100) -> None:
    """Visualize prediction results on the imported images."""

    print(f"Saving visualization for image {imgs.path.name}\nplease wait...")

    with rasterio.open(imgs.path) as src:
        # Use overviews for downsampled read if available
        if src.overviews(1):
            overview_level = src.overviews(1)[-1]
            h = src.height // overview_level
            w = src.width // overview_level
            rgb = src.read(out_shape=(src.count, h, w))
        else:
            rgb = src.read()

        rgb = normalize_to_rgb(rgb)                               # (3, H, W)
        rgb = np.moveaxis(rgb, 0, -1)                      # (H, W, 3)

    minx, miny, maxx, maxy = imgs.bounds

    fig, ax = plt.subplots(1, 1, figsize=(12, 12))
    ax.imshow(rgb, extent=[minx, maxx, miny, maxy])

    if not pred_gdf.empty:
        pred_gdf.plot(ax=ax, facecolor="none", edgecolor="red", linewidth=1.5)
        attr_columns = [c for c in pred_gdf.columns if c.startswith("attr_")]
        for _, row in pred_gdf.iterrows():
            text = str(row.class_id)
            # Append abbreviated names of attributes classified as present
            present = [c[len("attr_"):][:4] for c in attr_columns
                       if row[c] == row[c] and float(row[c]) >= 0.5]
            if present:
                text += "\n" + ",".join(present)
            ax.annotate(text, (row.geometry.centroid.x, row.geometry.centroid.y),
                        color="red", fontsize=6, ha="center")

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(f"Predictions — {imgs.path.name} detections")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# python data_io/export.py testing
if __name__ == "__main__":
    from data_io.raster import *
    from inference.predict import *

    from inference.postprocess import merge_chip_predictions, filter_by_confidence, apply_nms
    from utils.device import get_device

    input_dir = Path("/Users/yesac/Schmidt/ODEON/dev_testing/inference_test_0324/input_image")
    weights_path = Path("/Users/yesac/Schmidt/ODEON/dev_testing/inference_test_0324/best.pt")
    output_path = Path("/Users/yesac/Schmidt/ODEON/dev_testing/inference_test_0324/output")
    output_path.mkdir(parents=True, exist_ok=True)

    inf_cfg = InferenceConfig(batch_size=16,
                              tile_size=512,
                              overlap=0.1,
                              confidence_threshold=0.5,
                              nms_iou_threshold=0.3)

    imgs = read_all_images(input_dir)
    device = get_device()

    for img_meta in imgs:
        print(f"\n--- Full pipeline: {img_meta.path.name} ---")

        # Step 1: predict
        raw_preds = predict_tiles(weights_path, img_meta, inf_cfg, device, progress_callback=progress_bar)
        print(f"  Raw detections: {len(raw_preds)}")

        # Step 2: merge -> filter -> NMS
        merged = merge_chip_predictions(raw_preds, img_meta)
        filtered = filter_by_confidence(merged, inf_cfg.confidence_threshold)
        final = apply_nms(filtered, inf_cfg.nms_iou_threshold)
        print(f"  Final detections: {len(final)}")

        # Step 3: convert to GeoDataFrame
        pred_gdf = pred_to_geodf(final, img_meta.crs_epsg)
        print(f"  GeoDataFrame rows: {len(pred_gdf)}")

        # Step 4: export GeoJSON
        geojson_path = output_path / f"{img_meta.path.stem}_predictions.geojson"
        export_geojson(pred_gdf, geojson_path)
        print(f"  Saved GeoJSON: {geojson_path}")

        # Step 5: export CSV
        csv_path = output_path / f"{img_meta.path.stem}_predictions.csv"
        export_csv(pred_gdf, csv_path)
        print(f"  Saved CSV: {csv_path}")

        # Step 6: visualization
        viz_path = output_path / f"{img_meta.path.stem}_predictions.png"
        visualization(img_meta, pred_gdf, viz_path, dpi=100)
        print(f"  Saved visualization: {viz_path}")

    print("\nexport.py test complete.")
