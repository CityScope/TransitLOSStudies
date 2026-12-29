"""Merges every state whose counties have finished and whose merge is missing or older than its newest county.

    python merge_ready.py [--loop SECONDS]
"""
import sys
import time

import geopandas as gpd

from merge_state import ROOT, STATES, merge, slug
from run_state import ABBR


def ready_states() -> list[str]:
    """States due for a merge."""
    out = []
    for state in ABBR:
        f = ROOT / "cache" / "us_boundaries" / state.replace(" ", "") / "county.geoparquet"
        if not f.exists():
            continue
        ids = gpd.read_parquet(f)["GEOID"].tolist()
        base = STATES / slug(state) / "counties"
        res = [base / g / "results" / "metro" / "downloads" / "h3_res10.parquet" for g in ids]
        if not all(p.exists() or (base / p.parts[-5] / "no_transit.txt").exists() for p in res):
            continue
        res = [p for p in res if p.exists()]
        if not res:
            continue
        done = STATES / slug(state) / "results_counties" / "metro" / "downloads" / "h3_res10.parquet"
        if not done.exists() or done.stat().st_mtime < max(p.stat().st_mtime for p in res):
            out.append(state)
    return out


def main() -> None:
    """Command line."""
    loop = int(sys.argv[sys.argv.index("--loop") + 1]) if "--loop" in sys.argv else 0
    while True:
        for s in ready_states():
            try:
                merge(s)
            except Exception as exc:  # noqa: BLE001
                print("merge failed", s, exc, flush=True)
        if not loop:
            break
        time.sleep(loop)


if __name__ == "__main__":
    main()
