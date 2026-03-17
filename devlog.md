Build Order (bottom-up, YOLO first)

**Phase 1 — reading data**

1. `config.py` — dataclasses
2. `io/raster.py` — read a .tif, get metadata, extract a window
3. `io/vector.py` — read a geojson, parse classes.txt, rasterize labels to bboxes
4. `utils/geo.py` — CRS alignment, pixel↔geo conversion
5. `utils/device.py` — GPU detection

**Phase 2 — tiling**

6. `tiling/checks.py` — nodata validation
7. `tiling/positive.py` — chip around labeled features, convert polygons to YOLO bboxes
8. `tiling/negative.py` — sample background tiles

**Phase 3 — YOLO**

9. `data/prepare.py` — just format_for_yolo and split_tiles initially
10. `data/augment.py` — basic flips/rotates
11. `data/balance.py` — class weights + oversampling
12. `data/dataset.py` — just create_yolo_dataset (writes data.yaml)
13. `models/yolo.py` — ultralytics wrapper (thinnest layer in the project)
14. `train/trainer.py` — for YOLO this mostly delegates to ultralytics

**Phase 4 — inference**

15. `inference/predict.py` — sliding window + predict_yolo
16. `inference/postprocess.py` — NMS, boxes→polygons
17. `inference/georef.py` — predictions→GeoDataFrame
18. `io/export.py` — write GeoJSON + CSV

**Phase 5 — integration**

19. `main.py` — the CLI wizard, once everything beneath it works

**Phase 6 — future devs**

20+. U-Net → Faster R-CNN → Mask R-CNN (each one plugs into the existing pipeline)
