"""
FastAPI application for the ODEON web app.

JSON API under /api, static frontend (webapp/static) at /. Meant to run
locally on the archaeologist's machine — no auth, binds to 127.0.0.1.

Author: Casey H. Shi
"""

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from webapp import __version__, backbones, datasets, jobs, registry
from webapp.backbones import BackboneError
from webapp.datasets import DatasetError
from webapp.jobs import JobError
from webapp.registry import RegistryError

STATIC_DIR = Path(__file__).parent / "static"

api = APIRouter(prefix="/api")


# ── Request bodies ───────────────────────────────────────────────────────────

class ProjectIn(BaseModel):
    name: str
    prepared_dir: str


class BoxIn(BaseModel):
    class_id: int
    bbox: list[float]
    feature_id: int = -1
    polygon: Optional[list[float]] = None    # normalized [x1, y1, ...] segmentation ring


class BoxesIn(BaseModel):
    boxes: list[BoxIn]


class AttributeValuesIn(BaseModel):
    values: dict[str, Optional[int]]


class AttributeIn(BaseModel):
    name: str


class JobIn(BaseModel):
    type: str
    title: str = ""
    project_id: Optional[str] = None
    config: dict = {}


class PathCheckIn(BaseModel):
    path: str
    kind: str = "dir"                    # "dir" | "file"
    extensions: Optional[list[str]] = None


class BackboneIn(BaseModel):
    name: str
    path: str
    arch: str = "resnet50"
    notes: str = ""


# ── Helpers ──────────────────────────────────────────────────────────────────

def _prepared_dir(project_id: str) -> Path:
    return Path(registry.get_project(project_id)["prepared_dir"])


# ── Projects ─────────────────────────────────────────────────────────────────

@api.get("/health")
def health():
    return {"app": "ODEON Web", "version": __version__}


@api.get("/projects")
def get_projects():
    projects = []
    for project in registry.list_projects():
        entry = dict(project)
        try:
            entry["summary"] = datasets.summary(Path(project["prepared_dir"]))
        except (DatasetError, Exception) as e:      # dataset moved or broken
            entry["error"] = str(e)
        projects.append(entry)
    return {"projects": projects}


@api.post("/projects")
def post_project(body: ProjectIn):
    project = registry.add_project(body.name, body.prepared_dir)
    return {"project": project,
            "summary": datasets.summary(Path(project["prepared_dir"]))}


@api.get("/projects/{project_id}")
def get_project(project_id: str):
    project = registry.get_project(project_id)
    registry.touch_project(project_id)
    return {"project": project,
            "summary": datasets.summary(Path(project["prepared_dir"]))}


@api.delete("/projects/{project_id}")
def delete_project(project_id: str):
    registry.remove_project(project_id)
    return {"removed": project_id}


# ── Chips and boxes ──────────────────────────────────────────────────────────

@api.get("/projects/{project_id}/chips")
def get_chips(project_id: str,
              split: Optional[str] = None,
              kind: Optional[str] = None,
              class_id: Optional[int] = None,
              augmented: bool = False,
              q: str = "",
              page: int = Query(1, ge=1),
              per_page: int = Query(60, ge=1, le=500)):
    return datasets.list_chips(_prepared_dir(project_id), split, kind,
                               class_id, augmented, q, page, per_page)


@api.get("/projects/{project_id}/chips/{chip_id}")
def get_chip(project_id: str, chip_id: str):
    return datasets.get_chip(_prepared_dir(project_id), chip_id)


@api.get("/projects/{project_id}/chips/{chip_id}/image")
def get_chip_image(project_id: str, chip_id: str, thumb: bool = False):
    prepared_dir = _prepared_dir(project_id)
    if thumb:
        return Response(datasets.chip_thumbnail_png(prepared_dir, chip_id),
                        media_type="image/png")
    return FileResponse(datasets.chip_image_path(prepared_dir, chip_id),
                        media_type="image/png")


@api.put("/projects/{project_id}/chips/{chip_id}/boxes")
def put_boxes(project_id: str, chip_id: str, body: BoxesIn):
    return datasets.save_boxes(_prepared_dir(project_id), chip_id,
                               [box.model_dump() for box in body.boxes])


# ── Features and attributes ──────────────────────────────────────────────────

@api.get("/projects/{project_id}/features")
def get_features(project_id: str,
                 class_id: Optional[int] = None,
                 attr: Optional[str] = None,
                 value: Optional[str] = None,
                 page: int = Query(1, ge=1),
                 per_page: int = Query(48, ge=1, le=500)):
    return datasets.list_features(_prepared_dir(project_id), class_id,
                                  attr, value, page, per_page)


@api.get("/projects/{project_id}/features/{feature_id}/crop")
def get_feature_crop(project_id: str, feature_id: int,
                     margin: float = Query(0.5, ge=0.0, le=3.0)):
    return Response(
        datasets.feature_crop_png(_prepared_dir(project_id), feature_id, margin),
        media_type="image/png")


@api.put("/projects/{project_id}/features/{feature_id}/attributes")
def put_attributes(project_id: str, feature_id: int, body: AttributeValuesIn):
    return datasets.set_attributes(_prepared_dir(project_id), feature_id,
                                   body.values)


@api.post("/projects/{project_id}/attributes")
def post_attribute(project_id: str, body: AttributeIn):
    return {"attributes":
            datasets.add_attribute(_prepared_dir(project_id), body.name)}


# ── Jobs (prepare / train / infer run as background subprocesses) ────────────

@api.get("/jobs")
def get_jobs(project_id: Optional[str] = None, limit: int = Query(50, le=200)):
    return {"jobs": jobs.list_jobs(project_id, limit),
            "running": jobs.running_count()}


@api.post("/jobs")
def post_job(body: JobIn):
    return jobs.create_job(body.type, body.title, body.config, body.project_id)


@api.get("/jobs/{job_id}")
def get_job_record(job_id: str):
    return jobs.get_job(job_id)


@api.get("/jobs/{job_id}/log")
def get_job_log(job_id: str):
    return {"log": jobs.job_log(job_id)}


@api.post("/jobs/{job_id}/cancel")
def post_job_cancel(job_id: str):
    return jobs.cancel_job(job_id)


@api.get("/jobs/{job_id}/metrics")
def get_job_metrics(job_id: str):
    return jobs.job_metrics(job_id)


@api.get("/jobs/{job_id}/results")
def get_job_results(job_id: str):
    path = jobs.job_dir(job_id) / "results" / "results.json"
    if not path.exists():
        raise JobError("No results bundle for this job (yet).")
    return FileResponse(path, media_type="application/json")


@api.get("/jobs/{job_id}/results/image/{name}")
def get_job_results_image(job_id: str, name: str):
    path = (jobs.job_dir(job_id) / "results" / name).resolve()
    if path.parent != (jobs.job_dir(job_id) / "results").resolve() \
            or not path.exists():
        raise JobError(f"No such results image: {name}")
    return FileResponse(path, media_type="image/png")


@api.get("/jobs/{job_id}/results/file/{name}")
def get_job_export_file(job_id: str, name: str):
    """Serve one exported prediction file (GeoJSON/CSV/PNG) from the run dir."""
    record = jobs.get_job(job_id)
    run_dir = record.get("outputs", {}).get("run_dir")
    if not run_dir:
        raise JobError("This job has no export directory.")
    path = (Path(run_dir) / name).resolve()
    if path.parent != Path(run_dir).resolve() or not path.exists():
        raise JobError(f"No such export: {name}")
    return FileResponse(path, filename=name)


# ── Pipeline helpers (form support) ──────────────────────────────────────────

@api.post("/check-path")
def post_check_path(body: PathCheckIn):
    path = Path(body.path).expanduser()
    if body.kind == "dir":
        ok = path.is_dir()
        detail = "" if ok else "Directory not found."
    else:
        ok = path.is_file()
        detail = "" if ok else "File not found."
        if ok and body.extensions and path.suffix.lower() not in body.extensions:
            ok, detail = False, f"Expected {' / '.join(body.extensions)} file."
    return {"ok": ok, "detail": detail, "path": str(path)}


@api.get("/detect-attributes")
def get_detect_attributes(labels_path: str):
    from data_io.vector import read_geojson, detect_attribute_columns
    path = Path(labels_path).expanduser()
    if not path.is_file():
        raise DatasetError(f"Labels file not found: {path}")
    return {"columns": detect_attribute_columns(read_geojson(path))}


@api.get("/geojson-columns")
def get_geojson_columns(labels_path: str):
    """All non-geometry property columns — used to pick the source-image column."""
    from data_io.vector import read_geojson
    path = Path(labels_path).expanduser()
    if not path.is_file():
        raise DatasetError(f"Labels file not found: {path}")
    gdf = read_geojson(path)
    return {"columns": [c for c in gdf.columns if c != "geometry"]}


@api.get("/projects/{project_id}/weights")
def get_project_weights(project_id: str):
    """List trained .pt files across all of the project's per-run folders."""
    root = _prepared_dir(project_id).parent
    search_dirs = []
    if (root / "runs").is_dir():
        search_dirs += sorted((root / "runs").glob("*/weights"), reverse=True)
    if (root / "weights").is_dir():                 # legacy single-folder layout
        search_dirs.append(root / "weights")

    found, seen = [], set()
    for weights_dir in search_dirs:
        for path in sorted(weights_dir.rglob("*.pt")):
            if path in seen or path.stat().st_size == 0:
                continue
            seen.add(path)
            try:
                label = str(path.relative_to(root))
            except ValueError:
                label = path.name
            found.append({
                "path": str(path), "label": label,
                "kind": "ma" if path.name.startswith("ma_") else "od",
            })
    return {"weights": found}


# ── Backbone registry (custom Faster R-CNN backbone checkpoints) ─────────────

@api.get("/backbones")
def get_backbones():
    return {"backbones": backbones.list_backbones()}


@api.post("/backbones")
def post_backbone(body: BackboneIn):
    return {"backbone": backbones.add_backbone(body.name, body.path,
                                               body.arch, body.notes)}


@api.delete("/backbones/{backbone_id}")
def delete_backbone(backbone_id: str):
    backbones.remove_backbone(backbone_id)
    return {"removed": backbone_id}


# ── App assembly ─────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(title="ODEON Web", version=__version__)

    @app.middleware("http")
    async def no_cache_static(request: Request, call_next):
        # Local tool: always revalidate the frontend so ODEON upgrades and
        # edits show up without users having to fight the browser cache.
        response = await call_next(request)
        if not request.url.path.startswith("/api"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.exception_handler(DatasetError)
    async def dataset_error(request: Request, exc: DatasetError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(RegistryError)
    async def registry_error(request: Request, exc: RegistryError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(JobError)
    async def job_error(request: Request, exc: JobError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(BackboneError)
    async def backbone_error(request: Request, exc: BackboneError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    app.include_router(api)
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
    return app
