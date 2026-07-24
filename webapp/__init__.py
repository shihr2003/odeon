"""
ODEON Web — a local, browser-based workbench over ODEON prepared datasets.

Serves a zero-build frontend (webapp/static) and a small JSON API that reuses
the pipeline's own data functions, so everything the browser edits stays
readable by the training workflows (manifest.json, YOLO labels, COCO).

Run with:  python -m webapp
Author: Casey H. Shi
"""

__version__ = "0.1.0"
