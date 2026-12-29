"""Observed transit use below the municipality per province, the outcome tables of the Spain fit.

    python fit/outcomes.py [province code ...]      # default: every province with a census grid

Writes ``provinces/<code>/results/outcomes.parquet``: one row per survey polygon of ``transit_share.layers(measure="transit_motorized")``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
PROVINCES = HERE / "provinces"
ABNORMAL_SHARE = 0.05   # transit share that is abnormal with only interregional service (usual 1-3 %)


def build(folder: Path, layers: list) -> int:
    """Writes ``<folder>/results/outcomes.parquet`` from the source polygons inside the province.

    Sources overlap: the finest wins, a coarser polygon keeps only what finer ones do not cover.
    Columns: ``GEOID``, ``share_tc`` (transit / (transit + motorized)), ``n_tc`` (census population), ``n_sample_tc`` (empty),
    ``basis``/``source`` (survey), ``route_levels``, ``polygon_type``, ``survey_date``, ``resolution`` (0 very low .. 3 high), ``resolution_name``.
    Polygons with no local or regional line but an abnormal share (``ABNORMAL_SHARE``) go to ``outcomes_excluded.parquet``:
    their urban service is missing from the feeds.

    Args:
        folder: Province folder with ``county.gpkg`` and ``results/``.
        layers: Survey layers, any order.

    Returns:
        Number of units.
    """
    import h3
    from shapely.ops import unary_union

    province = gpd.read_file(folder / "county.gpkg").to_crs(4326).union_all()
    cells = pd.read_parquet(folder / "results" / "metro" / "downloads" / "h3_res11.parquet", columns=["h3_cell", "population"]).drop_duplicates("h3_cell")
    ll = np.array([h3.cell_to_latlng(c)[::-1] for c in cells["h3_cell"]], float)
    pts = gpd.GeoDataFrame({"pop": cells["population"].to_numpy(float)}, geometry=gpd.points_from_xy(ll[:, 0], ll[:, 1]), crs=4326)
    stops = gpd.read_parquet(folder / "results" / "stops.parquet").to_crs(4326)
    order = sorted(layers, key=lambda ly: float(ly.polygons.to_crs(3035).area.median()))   # the smallest polygons first = the finest source first
    covered, rows = None, []
    for lay in order:
        g = lay.polygons.to_crs(4326)
        g = g[g.representative_point().within(province)].reset_index(drop=True)
        if g.empty:
            continue
        full = g.geometry.to_numpy()
        geom = g.geometry if covered is None else g.geometry.difference(covered)
        g = g.assign(geometry=geom.to_numpy(), full=full)
        g = g[~g.geometry.is_empty].reset_index(drop=True)
        covered = unary_union([covered, *lay.polygons.to_crs(4326).geometry]) if covered is not None else unary_union(list(lay.polygons.to_crs(4326).geometry))
        if g.empty:
            continue
        j = gpd.sjoin(pts, g[["geometry"]].assign(unit=np.arange(len(g))), how="inner", predicate="within")
        pop = j.groupby("unit")["pop"].sum().reindex(range(len(g))).fillna(0.0)
        a = lay.attrs or {}
        out = gpd.GeoDataFrame({"GEOID": [f"{lay.name}:{i}" for i in range(len(g))], "share_tc": g[lay.column].to_numpy(float), "n_tc": pop.to_numpy(), "n_sample_tc": np.nan,
                                "basis": lay.name, "source": lay.name, "polygon_type": a.get("polygon_type", ""), "survey_date": a.get("survey_date", ""),
                                "resolution": g["resolution"].to_numpy() if "resolution" in g else -1,
                                "resolution_name": g["resolution_name"].to_numpy() if "resolution_name" in g else ""}, geometry=g.geometry.to_numpy(), crs=4326)
        # lines counted: inside the municipality, or within 2 km of a smaller polygon
        reach = 0 if a.get("polygon_type") in ("municipality", "macrozone") else 2000
        area = gpd.GeoSeries(g["full"].to_numpy(), crs=4326)
        area = area if reach == 0 else gpd.GeoSeries(area.to_crs(3035).buffer(reach).to_crs(4326).to_numpy(), crs=4326)
        hit = gpd.sjoin(stops[["route_levels", "geometry"]], gpd.GeoDataFrame({"u": np.arange(len(g))}, geometry=area.to_numpy(), crs=4326), how="inner", predicate="within")
        lv = hit.groupby("u")["route_levels"].agg(lambda x: "; ".join(sorted({t.strip() for v in x for t in str(v).split(";") if t.strip()})))
        out["route_levels"] = lv.reindex(range(len(g))).fillna("").to_numpy()
        lv = out["route_levels"].fillna("")
        has_urban = lv.str.contains("local") | lv.str.contains(r"(?:^|; )regional", regex=True)
        out["missing_urban_service"] = ~has_urban & (out["share_tc"] >= ABNORMAL_SHARE)
        rows.append(out[out["n_tc"] > 0])
    if not rows:
        return 0
    res = pd.concat(rows, ignore_index=True)
    res[res["missing_urban_service"]].to_parquet(folder / "results" / "outcomes_excluded.parquet")
    res = res[~res["missing_urban_service"]].reset_index(drop=True)
    res.to_parquet(folder / "results" / "outcomes.parquet")
    return len(res)


def main() -> None:
    """Builds the tables of the provinces on the command line."""
    from pycensus.transport.mobility.regions.spain import transit_share

    layers = transit_share.layers(measure="transit_motorized")
    want = sys.argv[1:] or sorted(p.name for p in PROVINCES.iterdir() if (p / "results" / "metro" / "downloads" / "h3_res11.parquet").exists())
    for code in want:
        n = build(PROVINCES / code, layers)
        print(f"{code}: {n} units", flush=True)


if __name__ == "__main__":
    main()
