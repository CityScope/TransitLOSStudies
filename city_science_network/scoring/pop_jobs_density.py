"""Density of residents plus jobs within each radius, for cities with jobs, added to ``results/stats_full.json``.

    python scoring/pop_jobs_density.py [city ...]     # then bake_stats.py <city>

From ``population`` and ``workplaceJobs`` of the res-9 downloads (``transitlos.access.neighbourhood``)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from bake_stats import full_file

HERE = Path(__file__).resolve().parents[1]


def table(city: str) -> pd.DataFrame | None:
    """Res-9 cells with ``pop_jobs_total_per_km2_buffer_<radius>``; None without jobs."""
    import pyarrow.parquet as pq
    from transitlos.access import neighbourhood as nb

    f = HERE / city / "results" / "downloads" / "h3_res9.parquet"
    if not f.is_file() or not {"population", "workplaceJobs"} <= set(pq.read_schema(f).names):
        return None
    t = pd.read_parquet(f, columns=["h3_cell", "population", "workplaceJobs"]).drop_duplicates("h3_cell")
    if not t["workplaceJobs"].fillna(0).sum() > 0:
        return None
    t[nb.POP_JOBS] = t["population"].fillna(0) + t["workplaceJobs"].fillna(0)
    return nb.add_pop_jobs_densities(t)[["h3_cell", *nb.POP_JOBS_COLUMNS]]


def run(city: str) -> bool:
    """Write the columns into every area of ``stats_full.json``."""
    f, t = full_file(city), table(city)
    if t is None or not f.is_file():
        return False
    t = t.set_index("h3_cell")
    data = json.loads(f.read_text(encoding="utf-8"))
    for a in data.values():
        if isinstance(a, dict) and isinstance(a.get("h3_cell"), list):
            for c, v in t.reindex(a["h3_cell"]).fillna(0).items():
                a[c] = [float(f"{x:.5g}") for x in v]
    f.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    return True


if __name__ == "__main__":
    for c in sys.argv[1:] or sorted(p.parents[1].name for p in HERE.glob("*/results/stats_full.json")):
        print(c, run(c), flush=True)
