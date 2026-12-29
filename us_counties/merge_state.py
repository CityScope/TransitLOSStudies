"""Joins the county runs of a state into ``states/<slug>/<out>/metro/downloads/``.

    python merge_state.py "Rhode Island" [--out results_counties]

Counties overlap by their margin: each keeps the H3 cells with centre inside its polygon and the census units with its GEOID prefix.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run_state import ROOT, STATES, slug  # noqa: E402

if TYPE_CHECKING:
    from shapely.geometry.base import BaseGeometry

CENSUS = ("census_block", "census_blockgroup", "census_tract", "census_county")


def inside(cells: pd.Series, county: BaseGeometry) -> np.ndarray:
    """True for the H3 cells whose centre lies in ``county`` (EPSG:4326)."""
    import h3
    import shapely

    ll = np.array([h3.cell_to_latlng(c) for c in cells.astype(str)])
    return shapely.contains_xy(county, ll[:, 1], ll[:, 0]) if len(ll) else np.zeros(0, bool)


def merge(state: str, out: str = "results_counties") -> dict:
    """Merge the finished counties of ``state``; return {file stem: rows}."""
    base = STATES / slug(state) / "counties"
    ids = gpd.read_parquet(ROOT / "cache" / "us_boundaries" / state.replace(" ", "") / "county.geoparquet")["GEOID"].tolist()
    dst = STATES / slug(state) / out / "metro" / "downloads"
    dst.mkdir(parents=True, exist_ok=True)
    parts: dict = {}
    done = []
    for g in ids:
        src = base / g / "results" / "metro" / "downloads"
        if not (src / "h3_res10.parquet").exists():
            continue
        done.append(g)
        county = gpd.read_file(base / g / "county.gpkg").to_crs(4326).union_all()
        for f in sorted(src.glob("*.parquet")):
            d = gpd.read_parquet(f) if "geometry" in pq.read_schema(f).names else pd.read_parquet(f)
            if f.stem.startswith("h3_res"):
                d = d[inside(d["h3_cell"], county)]
            elif f.stem in CENSUS:
                key = d["GEOID"].astype(str)
                d = d[key.str.startswith(g) if f.stem != "census_county" else key.eq(g)]
            parts.setdefault(f.stem, []).append(d)
    rows = {}
    for stem, ps in parts.items():
        d = pd.concat(ps, ignore_index=True)
        key = "h3_cell" if stem.startswith("h3_res") else "GEOID"
        d = d.drop_duplicates(key)
        if stem.startswith("h3_res") and "geometry" not in d:
            import h3
            from shapely.geometry import Polygon
            d = gpd.GeoDataFrame(d, geometry=[Polygon([(x, y) for y, x in h3.cell_to_boundary(c)]) for c in d["h3_cell"]], crs=4326)
        (gpd.GeoDataFrame(d, crs=4326) if "geometry" in d else d).to_parquet(dst / f"{stem}.parquet")
        rows[stem] = len(d)
    print(f"{state}: {len(done)}/{len(ids)} counties merged -> {dst}", rows, flush=True)
    return rows


def main() -> None:
    """Command line."""
    ap = argparse.ArgumentParser()
    ap.add_argument("state")
    ap.add_argument("--out", default="results_counties")
    a = ap.parse_args()
    merge(a.state, a.out)


if __name__ == "__main__":
    main()
