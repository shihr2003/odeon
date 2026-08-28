"""
Background job manager for the ODEON web app.

Long-running pipeline work (chip preparation, training, inference) runs in a
detached subprocess per job — `python -m webapp.runner <job_dir>` — so the web
server stays responsive and a crash in a job can never take the app down.

Each job lives in ~/.odeon/jobs/<job_id>/:
    job.json   status record (both manager and runner write it atomically)
    log.txt    combined stdout/stderr of the run
    results/   inference-job artifacts (overview PNGs + results.json)

Author: Casey H. Shi
"""

import csv
import json
import os
import signal
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path

JOBS_DIR = Path.home() / ".odeon" / "jobs"
JOB_TYPES = ("prepare", "augment", "train_od", "train_ma", "infer")
REPO_ROOT = Path(__file__).resolve().parent.parent


class JobError(Exception):
    """User-facing job problem (unknown id, bad type, ...)."""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def job_dir(job_id: str) -> Path:
    return JOBS_DIR / job_id


def read_job(job_id: str) -> dict:
    path = job_dir(job_id) / "job.json"
    if not path.exists():
        raise JobError(f"Unknown job: {job_id}")
    with open(path) as f:
        return json.load(f)


def write_job(record: dict) -> None:
    """Atomic job.json write (shared with webapp.runner)."""
    directory = job_dir(record["id"])
    directory.mkdir(parents=True, exist_ok=True)
    tmp = directory / "job.json.tmp"
    with open(tmp, "w") as f:
        json.dump(record, f, indent=1)
    os.replace(tmp, directory / "job.json")


def _pid_alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


def _reconcile(record: dict) -> dict:
    """If the runner process died without writing a final status, mark failed."""
    if record.get("status") == "running" and not _pid_alive(record.get("pid")):
        record["status"] = "failed"
        record["error"] = "Job process exited unexpectedly (see log)."
        record["finished"] = _now()
        write_job(record)
    return record


def create_job(job_type: str, title: str, config: dict,
               project_id: str = None) -> dict:
    """Create the job record and launch its runner subprocess."""
    if job_type not in JOB_TYPES:
        raise JobError(f"Unknown job type: {job_type}")

    record = {
        "id": uuid.uuid4().hex[:10],
        "type": job_type,
        "title": title.strip() or job_type,
        "project_id": project_id,
        "status": "running",
        "created": _now(),
        "finished": None,
        "error": None,
        "config": config,
        "outputs": {},
        "pid": None,
    }
    directory = job_dir(record["id"])
    directory.mkdir(parents=True, exist_ok=True)
    write_job(record)

    # Force UTF-8 in the child so pipeline/training output (em dashes, ellipses,
    # box-drawing progress bars, ultralytics glyphs) never trips a Windows
    # locale encoder and aborts the run mid-way.
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    # Isolate the job from the server's console so a job that crashes hard
    # (e.g. a native GDAL/rasterio fault) can never take down the terminal
    # running `python -m webapp`. On POSIX: its own session. On Windows:
    # CREATE_NO_WINDOW detaches it from the parent console, and a new process
    # group stops a Ctrl+C in the server from cascading into jobs.
    if sys.platform == "win32":
        isolation = {"creationflags": subprocess.CREATE_NO_WINDOW
                     | subprocess.CREATE_NEW_PROCESS_GROUP}
    else:
        isolation = {"start_new_session": True}

    log_file = open(directory / "log.txt", "w", encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, "-u", "-m", "webapp.runner", str(directory)],
        cwd=REPO_ROOT, stdout=log_file, stderr=subprocess.STDOUT,
        env=env, **isolation,
    )
    log_file.close()                     # child holds its own handle

    record["pid"] = process.pid
    write_job(record)
    return record


def get_job(job_id: str) -> dict:
    return _reconcile(read_job(job_id))


def list_jobs(project_id: str = None, limit: int = 50) -> list[dict]:
    records = []
    if JOBS_DIR.exists():
        for path in JOBS_DIR.iterdir():
            if (path / "job.json").exists():
                try:
                    record = _reconcile(read_job(path.name))
                except (JobError, json.JSONDecodeError):
                    continue
                if project_id and record.get("project_id") != project_id:
                    continue
                records.append(record)
    records.sort(key=lambda r: r["created"], reverse=True)
    return records[:limit]


def running_count() -> int:
    return sum(1 for r in list_jobs() if r["status"] == "running")


def job_log(job_id: str, tail_bytes: int = 64_000) -> str:
    path = job_dir(job_id) / "log.txt"
    if not path.exists():
        return ""
    size = path.stat().st_size
    with open(path, "rb") as f:
        if size > tail_bytes:
            f.seek(size - tail_bytes)
        data = f.read()
    text = data.decode("utf-8", errors="replace")
    # Normalize Windows line endings FIRST, otherwise every "...\r\n" line would
    # collapse to "" below (the \r sits at the line end) — which shows as a
    # growing but blank log pane. Then handle the *bare* \r that progress bars
    # use to rewrite a line in place, keeping only each line's final state.
    text = text.replace("\r\n", "\n")
    return "\n".join(line.rsplit("\r", 1)[-1] for line in text.split("\n"))


def _terminate(pid) -> None:
    """
    Best-effort stop of a job process. On POSIX the runner gets its own session
    (start_new_session), so signal the whole group to also stop child workers;
    on Windows os.killpg doesn't exist, so fall back to terminating the pid.
    """
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return
    try:
        if hasattr(os, "killpg"):
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)        # Windows: maps to TerminateProcess
    except (OSError, ProcessLookupError):
        pass


def cancel_job(job_id: str) -> dict:
    record = read_job(job_id)
    if record["status"] != "running":
        raise JobError("Job is not running.")
    _terminate(record.get("pid"))
    record["status"] = "canceled"
    record["finished"] = _now()
    write_job(record)
    return record


def job_metrics(job_id: str) -> dict:
    """Parse the training CSV a train job points at (outputs.log_csv)."""
    record = read_job(job_id)
    csv_path = record.get("outputs", {}).get("log_csv")
    if not csv_path or not Path(csv_path).exists():
        return {"columns": [], "rows": []}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        rows = []
        for row in reader:
            parsed = {}
            for key, value in row.items():
                try:
                    parsed[key] = float(value)
                except (TypeError, ValueError):
                    parsed[key] = None
            rows.append(parsed)
    return {"columns": columns, "rows": rows}
