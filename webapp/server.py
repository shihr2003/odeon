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

from webapp import __version__, datasets, registry
from webapp.datasets import DatasetError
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


class BoxesIn(BaseModel):
    boxes: list[BoxIn]


class AttributeValuesIn(BaseModel):
    values: dict[str, Optional[int]]


class AttributeIn(BaseModel):
    name: str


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


# ── App assembly ─────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(title="ODEON Web", version=__version__)

    @app.exception_handler(DatasetError)
    async def dataset_error(request: Request, exc: DatasetError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(RegistryError)
    async def registry_error(request: Request, exc: RegistryError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    app.include_router(api)
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
    return app
