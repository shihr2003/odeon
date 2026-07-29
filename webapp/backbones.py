"""
Backbone registry for the ODEON web app.

A "backbone" here is a named pointer to a pretrained backbone checkpoint that
can initialise a Faster R-CNN's feature extractor — e.g. ImageNet, Satlas
(Sentinel-2), RSP/MillionAID, or a CORONA-SSL run you produced. It's global
(~/.odeon/backbones.json), reusable across projects, and independent of any
dataset — registering one never copies or moves the checkpoint.

Author: Casey H. Shi
"""

import json
import os
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

BACKBONES_PATH = Path.home() / ".odeon" / "backbones.json"
LOCK_PATH = BACKBONES_PATH.with_suffix(".lock")
VALID_EXTS = {".pt", ".pth", ".ckpt", ".bin", ".safetensors"}


class BackboneError(Exception):
    """User-facing backbone-registry problem."""


@contextmanager
def _locked(timeout: float = 5.0):
    """Cross-process lockfile (same portable pattern as the project registry)."""
    BACKBONES_PATH.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout
    acquired = False
    while True:
        try:
            fd = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            acquired = True
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
    try:
        yield
    finally:
        if acquired:
            try:
                os.unlink(LOCK_PATH)
            except OSError:
                pass


def _read() -> list[dict]:
    if not BACKBONES_PATH.exists():
        return []
    with open(BACKBONES_PATH) as f:
        return json.load(f).get("backbones", [])


def _write(backbones: list[dict]) -> None:
    BACKBONES_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = BACKBONES_PATH.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump({"backbones": backbones}, f, indent=1)
    os.replace(tmp, BACKBONES_PATH)


def list_backbones() -> list[dict]:
    """Registered backbones, most recently added first. Flags missing files."""
    backbones = _read()
    for entry in backbones:
        entry["available"] = Path(entry["path"]).is_file()
    backbones.sort(key=lambda b: b["created"], reverse=True)
    return backbones


def get_backbone(backbone_id: str) -> dict:
    for entry in _read():
        if entry["id"] == backbone_id:
            return entry
    raise BackboneError(f"Unknown backbone id: {backbone_id}")


def add_backbone(name: str, path: str, arch: str = "resnet50",
                 notes: str = "") -> dict:
    """Register a backbone checkpoint. Validates the file exists and looks like weights."""
    name = name.strip()
    if not name:
        raise BackboneError("Backbone name cannot be empty.")
    ckpt = Path(path).expanduser()
    if not ckpt.is_file():
        raise BackboneError(f"Checkpoint file not found: {ckpt}")
    if ckpt.suffix.lower() not in VALID_EXTS:
        raise BackboneError(
            f"Unexpected file type '{ckpt.suffix}'. Expected a weights file "
            f"({', '.join(sorted(VALID_EXTS))}).")

    with _locked():
        backbones = _read()
        if any(Path(b["path"]) == ckpt.resolve() for b in backbones):
            raise BackboneError(f"Already registered: {ckpt}")
        entry = {
            "id": uuid.uuid4().hex[:8],
            "name": name,
            "path": str(ckpt.resolve()),
            "arch": arch.strip() or "resnet50",
            "notes": notes.strip(),
            "created": datetime.now().isoformat(timespec="seconds"),
        }
        backbones.append(entry)
        _write(backbones)
    return entry


def remove_backbone(backbone_id: str) -> None:
    """Unregister a backbone. The checkpoint on disk is left untouched."""
    with _locked():
        backbones = _read()
        remaining = [b for b in backbones if b["id"] != backbone_id]
        if len(remaining) == len(backbones):
            raise BackboneError(f"Unknown backbone id: {backbone_id}")
        _write(remaining)
