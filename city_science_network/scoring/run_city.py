"""Score one city map (``transitlos.access.area_run``).

    python scoring/run_city.py <city> [<city> ...]      # <city>/scoring/"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "tools")]
from transitlos.access import area_run  # noqa: E402
from transitlos.access.area_run import RES, P_PROFILES, K_STOPS, config, log, save_routes  # noqa: E402,F401


def profiles(city: str, out: Path, cfg: object, params: object) -> object:
    """Stop profiles of a city (``area_run.profiles``).

    Args:
        city: City folder name.
        out: Output folder.
        cfg: Run configuration.
        params: Score parameters.

    Returns:
        The result of ``area_run.profiles``.
    """
    return area_run.profiles(HERE / city, out, cfg, params)


def route_parts(city: str) -> list:
    """Route parts of a city for the map editor."""
    return area_run.route_parts(HERE / city)


def water(city: str) -> Path:
    """``results/water.parquet`` (lakes, rivers, sea), made once from the OpenStreetMap extract."""
    from code.city_config import CITY_CONFIGS

    import geopandas as gpd
    import pandas as pd
    from code.study_cache import osm_dir, resolve_cache_dir
    from pygeofeatures.landuse.worldwide.osm import coastline, load, sea
    from shapely.geometry import box
    from transitlos.country.landuse import keep

    f = HERE / city / "results" / "water.parquet"
    if not f.is_file():
        b, pbf = gpd.read_file(HERE / city / "aoi.gpkg").to_crs(4326).total_bounds, str(Path(osm_dir(resolve_cache_dir())) / CITY_CONFIGS[city].pbf_filename)
        coast, areas = coastline(pbf), load(pbf, b)
        keep(pd.concat([areas[areas["kind"] == "water"], sea(coast[coast.intersects(box(*b))])], ignore_index=True), f)
    return f


def run(city: str) -> dict:
    """Score the land of one city."""
    from code.study_cache import resolve_cache_dir

    return area_run.run(HERE / city, limit=lambda stations: area_run.land(HERE / city, stations, [water(city)], resolve_cache_dir()))


if __name__ == "__main__":
    for c in sys.argv[1:]:
        run(c)
