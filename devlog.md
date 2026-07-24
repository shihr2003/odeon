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

**Phase 7 — ODEON 0.3: SSD, two-stage MA classification, separated workflows**

20. `models/ssd.py` — SSD wrapper (ssd300_vgg16, ssdlite320_mobilenet_v3_large); `train_frcnn` generalized to `train_torch_detector` (shared loop for Faster R-CNN / SSD), inference branch dispatches on the bundle's model_type
21. `data/manifest.py` — persistent dataset manifest (`prepared/manifest.json`): classes, attributes, per-feature attribute values, per-chip records with per-box source-feature links. Prepared datasets are now model-agnostic (YOLO labels + data.yaml + COCO annotations always written) and reusable across training runs without regenerating chips
22. attribute plumbing — `detect_attribute_columns` auto-detects boolean-like columns in the labels GeoJSON; `PosChip.label_feature_ids` + a second albumentations label_field keep augmented boxes linked to their source feature
23. MA (multi-attribute) stage — `models/ma_classifier.py` (resnet50/resnet18/convnext_tiny multi-label head), `data/attributes.py` (FeatureCropDataset with context margin; annotation-template CSV export/import for datasets without attributes), `train/ma_trainer.py` (masked BCE so partially annotated data trains; early stop on val macro-F1)
24. MA inference — `export_detection_crops` (crop PNGs + crops_index.csv) bridges OD → MA; `inference/ma_predict.py` classifies any crops folder and merges attributes back into a geo-referenced GeoJSON; exports gain attr_* columns
25. `main.py` — six workflows sharing stage functions: full pipeline, prepare data, train OD, OD inference, train MA, MA inference. All pipeline logic lives in prompt-free functions (front-end ready)
