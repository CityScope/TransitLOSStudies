"""Land use of every stats cell, marker cell and map table: ``landuse``, a share per class and ``unbuildable_share``.

    python scoring/build_landuse.py CITY [CITY ...]     # <city>/results/landuse_{cells,markers}.parquet and the map tables; then the map build and bake_stats.py CITY

Areas from the city's OpenStreetMap extract."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import box

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "scoring")]
OSM = HERE.parent / "cache" / "osm"


def to_page(city: str, shares: pd.DataFrame) -> None:
    """Put the shares into ``results/stats_full.json``, the source of ``bake_stats.py``."""
    from bake_stats import full_file
    from pygeofeatures.landuse.worldwide.osm import SHARE_COLUMNS

    f = full_file(city)
    if f.is_file():
        table = shares.set_index(shares["h3_cell"].astype(str))
        data = json.loads(f.read_text(encoding="utf-8"))
        for a in data.values():
            if isinstance(a, dict) and isinstance(a.get("h3_cell"), list):
                for col in (*SHARE_COLUMNS, "unbuildable_share"):
                    a[col] = [round(float(v), 4) for v in table[col].reindex(a["h3_cell"]).fillna(0.0)]
        f.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


def to_tables(folder: Path, areas: gpd.GeoDataFrame) -> None:
    """Write the land use into the hexagon and census tables of the map."""
    from transitlos.country.landuse import add_to_table

    for f in sorted([*folder.glob("h3_res*.parquet"), *folder.glob("census_*.parquet")]):
        add_to_table(f, areas)
        print(folder.parents[1].name, f.name, flush=True)


def run(city: str) -> None:
    """Compute the shares of one city."""
    from bake_stats import marker_table
    from code.city_config import CITY_CONFIGS
    from pygeofeatures.landuse.worldwide.osm import cell_shares, coastline, load, sea
    from studytools.pipeline.checkpoints import _read_map_inputs_checkpoint

    d = HERE / city
    stats_grid = _read_map_inputs_checkpoint(d)[2]
    cells = stats_grid["h3_cell"].astype(str).tolist()
    poly = gpd.read_file(d / "un_metro.gpkg").to_crs(4326) if (d / "un_metro.gpkg").is_file() else None
    b = poly.total_bounds if poly is not None else gpd.GeoSeries(gpd.points_from_xy(*zip(*[__import__("h3").cell_to_latlng(c)[::-1] for c in cells[:2000]])), crs=4326).total_bounds
    m = 0.15
    bbox = (b[0] - m, b[1] - m, b[2] + m, b[3] + m)
    pbf = OSM / CITY_CONFIGS[city].pbf_filename
    print(city, "reading", pbf.name, flush=True)
    coast = coastline(str(pbf))
    areas = pd.concat([load(str(pbf), bbox), sea(coast[coast.intersects(box(*bbox))])], ignore_index=True)
    print(city, len(areas), "areas", areas["kind"].value_counts().to_dict(), flush=True)
    out = cell_shares(areas, cells)
    out.to_parquet(d / "results" / "landuse_cells.parquet")
    to_page(city, out)
    to_tables(d / "results" / "map_inputs_checkpoint", areas)
    cell_shares(areas, pd.read_parquet(marker_table(city), columns=["h3_cell"])["h3_cell"].astype(str).tolist()).to_parquet(d / "results" / "landuse_markers.parquet")
    print(city, "cells", len(out), "mean unbuildable share", round(float(out["unbuildable_share"].mean()), 3), flush=True)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        run(c)
