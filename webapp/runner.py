"""
Job subprocess entry point:  python -m webapp.runner <job_dir>

Reads job.json, runs the matching pipeline orchestration, and writes the
final status back. Stdout/stderr already point at the job's log.txt.

Author: Casey H. Shi
"""

import faulthandler
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path

# Dump a native-level traceback to the log if a C extension (GDAL/rasterio,
# torch, ...) crashes the interpreter, so a hard fault becomes a diagnosable
# log entry instead of a silent dead job.
faulthandler.enable()

# Make sure our own text output is UTF-8 even if the parent env didn't take.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

from webapp import jobs, pipeline

RUNNERS = {
    "prepare": pipeline.run_prepare,
    "augment": pipeline.run_augment,
    "train_od": pipeline.run_train_od,
    "train_ma": pipeline.run_train_ma,
    "infer": pipeline.run_infer,
}


def main():
    job_dir = Path(sys.argv[1])
    with open(job_dir / "job.json") as f:
        record = json.load(f)

    def update(**fields):
        """Merge fields into job.json mid-run (e.g. outputs.log_csv)."""
        current = jobs.read_job(record["id"])
        for key, value in fields.items():
            if key == "outputs":
                current.setdefault("outputs", {}).update(value)
            else:
                current[key] = value
        jobs.write_job(current)

    config = dict(record["config"])
    config["job_id"] = record["id"]
    config["results_dir"] = str(job_dir / "results")

    try:
        outputs = RUNNERS[record["type"]](config, update) or {}
        update(status="succeeded", outputs=outputs,
               finished=datetime.now().isoformat(timespec="seconds"))
    except Exception:
        traceback.print_exc()
        update(status="failed", error=traceback.format_exc(limit=3),
               finished=datetime.now().isoformat(timespec="seconds"))
        sys.exit(1)


if __name__ == "__main__":
    main()
