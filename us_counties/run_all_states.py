"""Runs every state, memory-scheduled, three at a time; states with a map.html are skipped.

    python run_all_states.py [State ...]
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
from transitlos.country.memsched import Job, run_jobs  # noqa: E402
from run_state import ABBR, STATES, slug  # noqa: E402


def main() -> None:
    """Command line."""
    peaks = json.load(open(HERE.parent / "peaks.json"))
    names = sys.argv[1:] or [s for s in ABBR]
    jobs = []
    for n in names:
        if (STATES / slug(n) / "map.html").exists():
            continue
        est = min(max(peaks.get("us_" + n.replace(" ", ""), 12.0) * 1.2, 8.0), 60.0)
        j = Job(n, ["python3", "-u", str(HERE / "run_state.py"), n], est)
        j.dial = [{"STUDY_CHUNK_H3_RES": "6"}, {"STUDY_CHUNK_H3_RES": "7"}]   # smaller pieces on low memory
        jobs.append(j)
    failed = run_jobs(jobs, cwd=HERE, log_dir=HERE / "logs", max_parallel=int(os.environ.get("US_PARALLEL", "3")), peaks=HERE.parent / "peaks.json")
    print("failed:", failed or "none")


if __name__ == "__main__":
    main()
