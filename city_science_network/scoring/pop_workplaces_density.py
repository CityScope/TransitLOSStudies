"""Density of residents plus workplaces within each radius, for cities with workplaces, added to ``results/stats_full.json``.

    python scoring/pop_workplaces_density.py [city ...]     # then bake_stats.py <city>

From ``population`` and ``workplaces`` of the res-9 downloads (``transitlos.access.neighbourhood``)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from bake_stats import full_file
from studytools.pipeline.column_names import FINE_WORKPLACES

HERE = Path(__file__).resolve().parents[1]


def table(city: str) -> pd.DataFrame | None:
    """Res-9 cells with ``pop_workplaces_total_per_km2_buffer_<radius>``; None without workplaces finer than the municipality."""
    import pyarrow.parquet as pq
    from transitlos.access import neighbourhood as nb

    f = HERE / city / "results" / "downloads" / "h3_res9.parquet"
    if not f.is_file() or not {"population", "workplaces"} <= (names := set(pq.read_schema(f).names)) or not names & set(FINE_WORKPLACES):
        return None
    t = pd.read_parquet(f, columns=["h3_cell", "population", "workplaces"]).drop_duplicates("h3_cell")
    if not t["workplaces"].fillna(0).sum() > 0:
        return None
    t[nb.POP_WORKPLACES] = t["population"].fillna(0) + t["workplaces"].fillna(0)
    return nb.add_pop_workplaces_densities(t)[["h3_cell", *nb.POP_WORKPLACES_COLUMNS]]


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
