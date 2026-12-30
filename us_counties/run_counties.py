"""Runs the counties of the given states, memory-scheduled, then merges each state; counties with a part are skipped.

    python run_counties.py "California" "Texas" ... | all
"""
import os
import sys
from pathlib import Path

import geopandas as gpd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
from merge_state import merge  # noqa: E402
from transitlos.country.memsched import Job, run_jobs  # noqa: E402
from run_state import ABBR, ROOT, STATES, slug  # noqa: E402


def main() -> None:
    """Command line."""
    STATES_ALL = [x for x in ABBR if (ROOT / "cache" / "us_boundaries" / x.replace(" ", "") / "county.geoparquet").exists()]

    os.environ.setdefault("PYTHONUTF8", "1")   # background scopes may have no UTF-8 locale
    PAR = int(os.environ.get("US_PARALLEL", "5"))
    jobs = []
    args = sys.argv[1:]
    if args == ["all"]:   # fewest counties first
        args = sorted((x for x in STATES_ALL), key=lambda x: len(gpd.read_parquet(ROOT / "cache" / "us_boundaries" / x.replace(" ", "") / "county.geoparquet")))
    for state in args:
        ids = gpd.read_parquet(ROOT / "cache" / "us_boundaries" / state.replace(" ", "") / "county.geoparquet")["GEOID"].tolist()
        for g in ids:
            c = STATES / slug(state) / "counties" / g
            if (c / "scoring" / "part.parquet").exists() or (c / "no_transit.txt").exists():   # done = has its part
                continue
            jobs.append(Job(f"{state}_{g}", ["python3", "-u", str(HERE / "run_county.py"), state, g], 25.0))
    print(len(jobs), "counties", flush=True)
    failed = run_jobs(jobs, cwd=HERE, log_dir=HERE / "logs_counties", max_parallel=PAR, peaks=HERE.parent / "peaks.json")
    print("failed:", failed or "none", flush=True)
    for state in args:   # finished counties only
        try:
            merge(state)
        except Exception as exc:  # noqa: BLE001
            print("merge failed", state, exc, flush=True)


if __name__ == "__main__":
    main()
