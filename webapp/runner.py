"""
Job subprocess entry point:  python -m webapp.runner <job_dir>

Reads job.json, runs the matching pipeline orchestration, and writes the
final status back. Stdout/stderr already point at the job's log.txt.

Author: Casey H. Shi
"""

import json
import sys
import traceback
from datetime import datetime
from pathlib import Path

from webapp import jobs, pipeline

RUNNERS = {
    "prepare": pipeline.run_prepare,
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
