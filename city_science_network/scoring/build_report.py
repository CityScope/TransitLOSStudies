"""Statistics of one city for the final report, per scoring and area: census correlations, potential curves and flags.

    python scoring/build_report.py CITY [CITY ...]     # report/parts/<city>_stats.json (no geography)

Run like the city's ``run.py``; reads ``results/map_inputs_checkpoint``."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tools"))

from studytools.pipeline.checkpoints import _read_map_inputs_checkpoint  # noqa: E402
from studytools.pipeline.areas import _stats_by_area  # noqa: E402
from studytools.pipeline.map_fields import _apply_map_field_policy, _ensure_worldpop_shares, filter_map_columns  # noqa: E402
from transitlos.access import city_net as CN  # noqa: E402
from transitlos.scoring import params as sc  # noqa: E402
from transitlos.map.build.native_resolution import column_labels
from transitlos.map.build.area_stats import area_statistics  # noqa: E402
from transitlos.map.build.fields import _stats_field_candidates  # noqa: E402

PRESETS = HERE / "scoring" / "presets" / "city_score.json"


def attach_landuse(gdf: pd.DataFrame, city: str) -> pd.DataFrame:
    """Add ``unbuildable_share`` (``build_landuse.py``) to the stats cells when the city has it."""
    f = HERE / city / "results" / "landuse_cells.parquet"
    if not f.is_file() or "h3_cell" not in gdf.columns or "unbuildable_share" in gdf.columns:
        return gdf
    lu = pd.read_parquet(f)[["h3_cell", "unbuildable_share"]]
    lu["h3_cell"] = lu["h3_cell"].astype(str)
    out = gdf.assign(_k=gdf["h3_cell"].astype(str)).merge(lu, left_on="_k", right_on="h3_cell", how="left", suffixes=("", "_lu")).drop(columns=["_k", "h3_cell_lu"], errors="ignore")
    return gpd.GeoDataFrame(out, geometry=gdf.geometry.name, crs=gdf.crs) if isinstance(gdf, gpd.GeoDataFrame) else out


def attach_workplace_densities(gdf: pd.DataFrame, city: str) -> pd.DataFrame:
    """Add the densities of people and workplaces within each radius when the city has fine workplaces."""
    from pop_workplaces_density import table

    t = table(city)
    if t is None:
        return gdf
    t = t.set_index("h3_cell").reindex(gdf["h3_cell"].astype(str)).fillna(0)
    return gdf.assign(**{c: t[c].to_numpy() for c in t.columns})


def clean(x: object) -> object:
    """Replace NaN and infinity with None and numpy scalars with Python ones."""
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        return clean(x.item())
    return x


def trim(cor: dict | None) -> dict | None:
    """Drop the local maps (geography) from a correlation result."""
    if not cor:
        return None
    out = {k: v for k, v in cor.items() if k not in ("columns",)}
    out["variables"] = [{k: v for k, v in x.items() if k != "local_map"} for x in cor.get("variables", [])]
    return out


def share_model(city: str) -> dict | None:
    """The city's level-of-service to transit-share line (``results/share_r2.json``), or None."""
    f = HERE / "scoring" / "results" / "share_r2.json"
    k = (json.loads(f.read_text()).get(city, {}).get("fit") or {}) if f.is_file() else {}
    return {x: k[x] for x in ("slope", "base")} if "slope" in k else None


def _scenario_levels(city: str, d: Path, net: CN.CityNet, stats_grid: pd.DataFrame) -> tuple:
    """Cells, presets and level of service of every cell per (scoring, scenario)."""
    presets = {p["name"]: sc.ScoreParams.from_json(json.dumps(p["params"])) for p in json.loads(PRESETS.read_text())}
    cells = stats_grid["h3_cell"].astype(str).tolist()
    R = CN.route_table(net, d)
    runs: dict = {}
    for name, params in presets.items():
        key, fast = {"Fit": "fit", "Literature": "literature"}.get(name), net.compiled(params, as_shown=True)
        factors = {"base": np.ones(net.n_routes)}
        sj = HERE / city / "scoring" / f"scenarios_{key}.json"
        if key and sj.is_file():
            rec = json.loads(sj.read_text())["scenarios"]
            for sk, rk in (("dial", "dial_x0.5"), ("goal", "goal_classes"), ("share", "share_classes")):
                if rk in rec:
                    ff = factors[sk] = np.ones(net.n_routes)
                    for r in R:
                        ff[r["idx"]] = 0.5 if sk == "dial" else rec[rk].get("route_factors", {}).get(r["id"], 1.0)
        for sk, ff in factors.items():
            runs[name, sk] = CN.level_of_hexagons(net.h3, net.pop, 100.0 * fast.cells(fast.values(ff)), cells)
    return cells, presets, runs


def _collect(presets: dict, runs: dict, by_area: dict, done: dict, out: dict) -> tuple:
    """Split the results into the comparison levels, base and scenario statistics; fill ``out["scorings"]``."""
    comp_h3 = {a: t["h3_cell"].astype(str).tolist() for a, t in by_area.items()}   # read by other places' comparisons
    comp_los: dict = {}
    full: dict = {n: {} for n in presets}   # web/<city>/stats_scoring.json
    scen_full: dict = {}   # web/<city>/stats_scenarios.json
    for (name, sk), level in runs.items():
        comp_los.setdefault(name, {})[sk] = {a: [round(float(v), 1) for v in level[t.index]] for a, t in by_area.items()}
        got = {a: done[name, sk, a] for a in by_area if done[name, sk, a]}
        shown = {a: {k: r[k] for k in ("correlation", "equity_curve")} for a, r in got.items()}
        if sk != "base":
            scen_full.setdefault(name, {})[sk] = shown
            continue
        full[name] = shown
        out["scorings"][name] = {a: {**{k: r[k] for k in ("cells", "people", "density_field", "mean_los")}, "correlation": trim(r["correlation"]),
                                     "potential": {"curve": r["equity_curve"], "people_by_flag": r["people_by_flag"]}} for a, r in got.items()}
    return comp_h3, comp_los, full, scen_full


def run(city: str, workers: int = 4) -> None:
    """Write the statistics of one city with ``workers`` processes."""
    d = HERE / city
    ck = _read_map_inputs_checkpoint(d)
    h3_by_resolution, census_by_level, stats_grid, _routes, core_mask = ck
    res = int((d / "results" / "map_inputs_checkpoint" / "stats_h3_resolution.txt").read_text())
    _apply_map_field_policy()
    _ensure_worldpop_shares(h3_by_resolution)
    stats_grid = filter_map_columns(d, h3_by_resolution, census_by_level, stats_grid)
    stats_grid = attach_workplace_densities(stats_grid, city)
    net = CN.CityNet.load(d)
    cells, presets, runs = _scenario_levels(city, d, net, stats_grid)
    out = {"city": city, "stats_resolution": res, "scorings": {}}
    grid = stats_grid.reset_index(drop=True)
    grid["level_of_service"] = 0.0
    by_area = {a: attach_landuse(t.assign(_row=t.index), city).set_index("_row") for a, t in _stats_by_area(d, grid, core_mask).items()}
    fields = _stats_field_candidates(next(iter(by_area.values())).drop(columns="unbuildable_share", errors="ignore"))
    rows = d / "results" / "census_metadata.json"
    labels = None
    if rows.is_file():
        labels = column_labels(json.loads(rows.read_text(encoding="utf-8")))
    done = area_statistics(by_area, fields, runs, share_model(city), workers, labels)
    comp_h3, comp_los, full, scen_full = _collect(presets, runs, by_area, done, out)
    (HERE / "report" / "parts").mkdir(parents=True, exist_ok=True)
    (HERE / "report" / "parts" / f"{city}_stats.json").write_text(json.dumps(clean(out)))
    web = d / "web" / city
    if web.is_dir():
        (web / "stats_scoring.json").write_text(json.dumps(clean(full)))
        (web / "stats_scenarios.json").write_text(json.dumps(clean(scen_full)))
    (HERE / city / "compare").mkdir(exist_ok=True)
    (HERE / city / "compare" / "los.json").write_text(json.dumps({"h3": comp_h3, "los": comp_los}))
    import adopt_report

    adopt_report.run(city)   # the page opens with these results
    print(city, {n: {a: (v["correlation"] or {}).get("r2_top_local") for a, v in ar.items()} for n, ar in out["scorings"].items()}, flush=True)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        run(c)
