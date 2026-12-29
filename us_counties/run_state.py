"""Runs the city-science pipeline for one US state into ``states/<slug>/``.

    python run_state.py "Rhode Island" [--prepare-only] [city-run flags]

Area: the state boundary; feeds with stops inside, hard-linked into ``gtfs/``.
Needs PYTHONPATH with the sibling packages and ``TransitLOSStudies/tools``.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import geopandas as gpd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
US_GTFS = ROOT / "cache" / "us_gtfs"
BOUNDARIES = ROOT / "cache" / "us_boundaries"
STATES = HERE / "states"


def slug(name: str) -> str:
    """Folder name of a state."""
    return name.lower().replace(" ", "_")


def write_core(folder: Path, state_abbr: str, geoid: str) -> None:
    """Writes ``core.gpkg``, the urban core, from a Census place.

    Args:
        folder: State folder.
        state_abbr: Two-letter state code.
        geoid: GEOID of the place.
    """
    if (folder / "core.gpkg").exists():
        return
    from studytools.city_core import GEOMETRY_FUNCS

    places = GEOMETRY_FUNCS["place"](state=state_abbr, year=2023)
    places[places["GEOID"] == geoid].to_crs(4326).to_file(folder / "core.gpkg", driver="GPKG")


def prepare(name: str) -> Path:
    """Create ``states/<slug>/`` with the state boundary and the linked feeds; return the folder."""
    from transitlos.transit.feed_select import feeds_for_area

    folder = STATES / slug(name)
    (folder / "gtfs").mkdir(parents=True, exist_ok=True)
    state_file = ROOT / "cache" / "us_boundaries" / name.replace(" ", "") / "state.geoparquet"
    state = gpd.read_parquet(state_file).to_crs(4326)[["geometry"]]
    if not (folder / "aoi.gpkg").exists():
        state.to_file(folder / "aoi.gpkg", driver="GPKG")
    for d in feeds_for_area([US_GTFS], state.union_all()):
        dst = folder / "gtfs" / d.name
        if dst.exists():
            continue
        dst.mkdir()
        for f in d.iterdir():
            if f.is_file():
                os.link(f, dst / f.name)
    return folder


def main() -> None:
    """Command line."""
    ap = argparse.ArgumentParser()
    ap.add_argument("state")
    ap.add_argument("--prepare-only", action="store_true")
    a, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    folder = prepare(a.state)
    print(f"{a.state}: {len(list((folder / 'gtfs').iterdir()))} feeds in {folder}", flush=True)
    if a.prepare_only:
        return
    pl = gpd.read_parquet(ROOT / "cache" / "us_boundaries" / a.state.replace(" ", "") / "place.geoparquet")
    write_core(folder, ABBR[a.state], str(pl.loc[pl["population"].idxmax(), "GEOID"]))
    from studytools.cli import parse_run_flags
    from studytools.config import CityConfig
    from studytools.params import GLOBAL_PARAMS
    from studytools.pipeline import run_city_study
    from studytools import cache as sc
    import dataclasses

    abbr = ABBR[a.state]
    cfg = CityConfig(
        key=slug(a.state), display_name=a.state, geocode_name=f"{a.state}, USA", country="USA", census_states=(abbr,),
        pbf_filename=f"us_{a.state.lower().replace(' ', '-')}.osm.pbf", worldpop_filename="usa_pop_2025_CN_100m_R2025A_v1.tif", stops_per_feed=True, worldpop_layers=False,
    )
    params = dataclasses.replace(GLOBAL_PARAMS, isochrone_chunk_h3_resolution=5, isochrone_chunk_buffer_m=2000.0)
    cache = sc.resolve_cache_dir()
    sc.apply_env(cache, "us")
    flags = parse_run_flags()
    if flags.dispatch(city_dir=folder, config=cfg, params=params, census_root=sc.pycensus_dir(cache, "us"), default_tile_workers=1):
        return
    run_city_study(city_dir=folder, config=cfg, params=params, streets_root=sc.osm_dir(cache), worldpop_root=sc.worldpop_dir(cache),
                   census_root=sc.pycensus_dir(cache, "us"), reuse_cached_los=flags.reuse_cached_los, tile_workers=1)


ABBR = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA", "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE",
    "District of Columbia": "DC", "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS",
    "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS",
    "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV", "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
    "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI",
    "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA",
    "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY",
}

if __name__ == "__main__":
    main()
