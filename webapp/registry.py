"""
Project registry for the ODEON web app.

A "project" here is a named pointer to a prepared dataset directory (the one
holding manifest.json). The registry lives in the user's home directory
(~/.odeon/projects.json) so it survives across ODEON checkouts and never
touches the datasets themselves — removing a project only unregisters it.

Author: Casey H. Shi
"""

import fcntl
import json
import os
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

REGISTRY_PATH = Path.home() / ".odeon" / "projects.json"
LOCK_PATH = REGISTRY_PATH.with_suffix(".lock")


class RegistryError(Exception):
    """User-facing registry problem (bad path, unknown project, duplicate)."""


@contextmanager
def _locked():
    """
    Exclusive advisory lock for read-modify-write cycles. The registry is
    edited by both the web server and job subprocesses (e.g. a prepare job
    registering its finished dataset), so mutations must not interleave.
    """
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def _read() -> list[dict]:
    if not REGISTRY_PATH.exists():
        return []
    with open(REGISTRY_PATH) as f:
        return json.load(f).get("projects", [])


def _write(projects: list[dict]) -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = REGISTRY_PATH.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump({"projects": projects}, f, indent=1)
    os.replace(tmp, REGISTRY_PATH)


def list_projects() -> list[dict]:
    """All registered projects, most recently opened first."""
    projects = _read()
    projects.sort(key=lambda p: p.get("last_opened") or p["created"], reverse=True)
    return projects


def get_project(project_id: str) -> dict:
    for project in _read():
        if project["id"] == project_id:
            return project
    raise RegistryError(f"Unknown project id: {project_id}")


def add_project(name: str, prepared_dir: str) -> dict:
    """Register a prepared dataset directory. Validates manifest presence."""
    name = name.strip()
    if not name:
        raise RegistryError("Project name cannot be empty.")

    path = Path(prepared_dir).expanduser().resolve()
    if not path.is_dir():
        raise RegistryError(f"Not a directory: {path}")
    if not (path / "manifest.json").exists():
        raise RegistryError(
            f"No manifest.json in {path}. Point at a prepared dataset "
            f"directory created by ODEON's data-preparation workflow (>= 0.3)."
        )

    with _locked():
        projects = _read()
        if any(Path(p["prepared_dir"]) == path for p in projects):
            raise RegistryError(f"Already registered: {path}")
        project = {
            "id": uuid.uuid4().hex[:8],
            "name": name,
            "prepared_dir": str(path),
            "created": datetime.now().isoformat(timespec="seconds"),
            "last_opened": None,
        }
        projects.append(project)
        _write(projects)
    return project


def touch_project(project_id: str) -> None:
    """Record that a project was just opened."""
    with _locked():
        projects = _read()
        for project in projects:
            if project["id"] == project_id:
                project["last_opened"] = datetime.now().isoformat(timespec="seconds")
                _write(projects)
                return


def remove_project(project_id: str) -> None:
    """Unregister a project. The dataset on disk is left untouched."""
    with _locked():
        projects = _read()
        remaining = [p for p in projects if p["id"] != project_id]
        if len(remaining) == len(projects):
            raise RegistryError(f"Unknown project id: {project_id}")
        _write(remaining)
