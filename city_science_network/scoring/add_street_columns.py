"""Add the street-network columns of ``street_centrality.py`` to the city's H3 and census tables.

    python scoring/add_street_columns.py [city ...]     # rewrites <city>/results/downloads/

Population-weighted mean of the res-11 cells of each cell or unit (plain mean where nobody lives)."""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import h3
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
CITIES = ["andorra", "beerseba", "boston", "concepcion", "gipuzkoa", "guadalajara", "hamburg", "san_francisco", "shanghai", "taipei", "toronto"]
POP = ("population", "census_residents", "worldpop_population")


def _wmean(frame: pd.DataFrame, key: str | np.ndarray, cols: list, w: np.ndarray) -> pd.DataFrame:
    """Population-weighted mean of ``cols`` per ``key`` (plain mean where the weights are 0).

    Args:
        frame: Table with ``cols``.
        key: Column name or group labels.
        cols: Numeric columns.
        w: Weight of each row (people).

    Returns:
        One row per group.
    """
    key = frame[key] if isinstance(key, str) else key
    v = frame[cols].to_numpy(float)
    ok = np.isfinite(v)
    num = pd.DataFrame(np.where(ok, v * w[:, None], 0.0), index=frame.index, columns=cols).groupby(key).sum()
    den = pd.DataFrame(np.where(ok, w[:, None], 0.0), index=frame.index, columns=cols).groupby(key).sum()
    plain = pd.DataFrame(np.where(ok, v, 0.0), index=frame.index, columns=cols).groupby(key).sum() / pd.DataFrame(ok.astype(float), index=frame.index, columns=cols).groupby(key).sum().replace(0, np.nan)
    return (num / den.replace(0, np.nan)).fillna(plain)


def run(city: str) -> None:
    """Add the street columns to every table of one city."""
    down = HERE / city / "results" / "downloads"
    targets = [d for d in (down, down.parent / "map_inputs_checkpoint") if d.is_dir()]   # the downloads and the tables the map/stats rebuild reads
    street = pd.read_parquet(HERE / city / "scoring" / "street_centrality.parquet")
    cols = [c for c in street.columns if c != "h3"]
    f11 = down / "h3_res11.parquet"   # a city without a res-11 table (Shanghai) weighs its street cells equally
    have = set(pd.read_parquet(f11).columns) if f11.is_file() else set()
    pc = next((c for c in POP if c in have), None)
    base = pd.read_parquet(f11, columns=["h3_cell"] + ([pc] if pc else [])) if f11.is_file() else street[["h3"]].rename(columns={"h3": "h3_cell"})
    w = pd.to_numeric(base[pc], errors="coerce").fillna(0.0).to_numpy() if pc else np.ones(len(base))
    cell = base[["h3_cell"]].merge(street.rename(columns={"h3": "h3_cell"}), on="h3_cell", how="left")
    for f in (g for d in targets for g in sorted(d.glob("h3_res*.parquet"))):
        res = int(f.stem.split("res")[1])
        t = gpd.read_parquet(f)
        t = t.drop(columns=[c for c in cols if c in t.columns])
        if res == 11:
            add = cell
        else:
            parent = [h3.cell_to_parent(c, res) for c in cell["h3_cell"]]
            add = _wmean(cell.assign(_p=parent), "_p", cols, w).rename_axis("h3_cell").reset_index()
        out = t.merge(add, on="h3_cell", how="left")
        gpd.GeoDataFrame(out, geometry="geometry", crs=t.crs).to_parquet(f)
    ll = np.array([h3.cell_to_latlng(c) for c in cell["h3_cell"]])
    pts = gpd.GeoDataFrame(cell.assign(_w=w), geometry=gpd.points_from_xy(ll[:, 1], ll[:, 0]), crs=4326)
    for f in (g for d in targets for g in sorted(d.glob("census_*.parquet"))):
        t = gpd.read_parquet(f)
        t = t.drop(columns=[c for c in cols if c in t.columns])
        j = gpd.sjoin(pts, t[["GEOID", "geometry"]].to_crs(4326), how="inner", predicate="within")
        add = _wmean(j, j["GEOID"].astype(str), cols, j["_w"].to_numpy(float)).rename_axis("GEOID").reset_index()
        t["GEOID"] = t["GEOID"].astype(str)
        t.merge(add, on="GEOID", how="left").pipe(lambda x: gpd.GeoDataFrame(x, geometry="geometry", crs=t.crs)).to_parquet(f)
    print(f"{city}: {len(cols)} street columns added to the H3 and census tables", flush=True)


if __name__ == "__main__":
    for c in (sys.argv[1:] or CITIES):
        run(c)
