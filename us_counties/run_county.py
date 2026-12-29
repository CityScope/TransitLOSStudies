"""Runs the city-science pipeline for one county, results only, into ``states/<slug>/counties/<geoid>/``.

    python run_county.py "Rhode Island" 44001 [--map]

Feeds: those with stops in the county; streets: the state's OSM extract; core: the most populated Census place (else the county).
``merge_state.py`` joins the counties.
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import geopandas as gpd
import pandas as pd

from run_state import ABBR, ROOT, STATES, US_GTFS, slug

if TYPE_CHECKING:
    from shapely.geometry.base import BaseGeometry


os.environ.setdefault("UAA_CHUNK_WORKERS", "4")   # isochrone worker processes
REACH_M = 20000.0   # longest car access distance, m; the county margin is half


def merged_states_pbf(states: list[str], osm: Path) -> str:
    """Merges the extracts of several states (smaller than the country file); returns the file name."""
    from pygeofeatures.osm import merge_extracts as merge_pbfs

    name = "us_merged_" + "_".join(sorted(ABBR[x] for x in states)) + ".osm.pbf"
    merge_pbfs([osm / f"us_{x.lower().replace(' ', '-')}.osm.pbf" for x in sorted(states)], osm / name)
    return name


def osm_extract(state: str, states: list[str], halo: gpd.GeoDataFrame) -> str:
    """Street extract for the area, built once per set of states and listed in ``cache/osm/us_halo_pbf.json``.

    Args:
        state: State of the county.
        states: States the area touches.
        halo: Area with margin (not used).

    Returns:
        File name in the shared OSM folder.
    """
    import fcntl
    import json

    own = f"us_{state.lower().replace(' ', '-')}.osm.pbf"
    if len(states) <= 1:
        return own
    osm = ROOT / "cache" / "osm"
    key = ",".join(sorted(ABBR[x] for x in states))
    with open(osm / "us_halo_pbf.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        reg = json.loads((osm / "us_halo_pbf.json").read_text()) if (osm / "us_halo_pbf.json").exists() else {}
        if key not in reg:
            reg[key] = merged_states_pbf(states, osm)
            (osm / "us_halo_pbf.json").write_text(json.dumps(reg, indent=1))
    return reg[key]


def prepare(state: str, geoid: str) -> Path:
    """Writes the county's area, feeds, extract name and core; returns the folder."""
    from transitlos.transit.buffered_area import prepare_area

    folder = STATES / slug(state) / "counties" / geoid
    data = ROOT / "cache" / "us_boundaries" / state.replace(" ", "")
    cty = gpd.read_parquet(data / "county.geoparquet").to_crs(4326)
    cty = cty[cty["GEOID"] == geoid][["geometry"]]
    found: dict = {}

    def whole_block_groups(ring: BaseGeometry) -> BaseGeometry:
        """Union of the block groups meeting the margin, so census totals match the area."""
        from studytools.city_core import GEOMETRY_FUNCS

        import fcntl

        found["states"] = [s for s in ABBR if (ROOT / "cache" / "us_boundaries" / s.replace(" ", "") / "state.geoparquet").exists()
                           and gpd.read_parquet(ROOT / "cache" / "us_boundaries" / s.replace(" ", "") / "state.geoparquet").to_crs(4326).union_all().intersects(ring)]
        lock = ROOT / "cache" / "us_county_bg.lock"   # shared boundary cache: one county at a time
        with open(lock, "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            bgs = gpd.GeoDataFrame(pd.concat([GEOMETRY_FUNCS["blockgroup"](state=ABBR[s], year=2023).to_crs(4326) for s in found["states"]]), crs=4326)
        bgs = bgs[bgs.intersects(ring)]
        # shrunk 5 m so block groups that only touch the edge do not count
        return gpd.GeoSeries([bgs.union_all()], crs=4326).to_crs(5070).buffer(-5).to_crs(4326).union_all()

    area = prepare_area(folder, cty, REACH_M, 5070, [US_GTFS], snap=whole_block_groups)
    states = found["states"]
    (folder / "states.txt").write_text(",".join(ABBR[s] for s in states))
    (folder / "pbf.txt").write_text(osm_extract(state, states, gpd.GeoDataFrame(geometry=[area], crs=4326)))
    if not (folder / "core.gpkg").exists():
        pl = gpd.read_parquet(data / "place.geoparquet").to_crs(4326)
        hit = pl[pl.intersects(cty.union_all())]
        core = hit.loc[[hit["population"].idxmax()], ["geometry"]].clip(cty) if len(hit) else cty
        core.to_file(folder / "core.gpkg", driver="GPKG")
    return folder


def main() -> None:
    """Command line."""
    ap = argparse.ArgumentParser()
    ap.add_argument("state")
    ap.add_argument("geoid")
    ap.add_argument("--map", action="store_true", help="also build the county's map (default: results only)")
    a, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    import shutil

    from county_run import NATIONAL
    if not (NATIONAL / "stations.parquet").exists():
        raise SystemExit("the national station table is missing: python county_run.py national")
    old = STATES / slug(a.state) / "counties" / a.geoid
    if old.exists() and not (old / "scoring" / "part.parquet").exists() and not (old / "no_transit.txt").exists():
        shutil.rmtree(old)   # unfinished or outdated run, all derived
    folder = prepare(a.state, a.geoid)
    from studytools import cache as sc
    from studytools.config import CityConfig
    from studytools.params import GLOBAL_PARAMS
    from studytools.pipeline import run_city_study

    cfg = CityConfig(
        key=f"{slug(a.state)}_{a.geoid}", display_name=a.state, geocode_name=f"{a.state}, USA", country="USA", census_states=tuple((folder / 'states.txt').read_text().split(',')),
        pbf_filename=(folder / "pbf.txt").read_text(), worldpop_filename="usa_pop_2025_CN_100m_R2025A_v1.tif", stops_per_feed=True, worldpop_layers=False, street_crop_connected=False,
    )
    params = dataclasses.replace(GLOBAL_PARAMS, h3_resolution=10, map_h3_resolutions=(5, 7, 8, 9, 10), isochrone_chunk_h3_resolution=5, isochrone_chunk_buffer_m=2000.0)
    cache = sc.resolve_cache_dir()
    sc.apply_env(cache, "us")
    try:
        run_city_study(city_dir=folder, config=cfg, params=params, streets_root=sc.osm_dir(cache), worldpop_root=sc.worldpop_dir(cache),
                       census_root=sc.pycensus_dir(cache, "us"), tile_workers=1, build_map=a.map)
    except ValueError as e:
        if "no feed produced any scored stop" not in str(e):
            raise
        (folder / "no_transit.txt").write_text(str(e))   # no transit: counts as finished
        print("no transit in", a.state, a.geoid, flush=True)
        return
    from compact_county import compact
    from county_run import part
    part(folder)   # needs the streets; merged later with the neighbours'
    print(f"compacted {a.state} {a.geoid}: {compact(folder) / 1e6:.0f} MB freed", flush=True)


if __name__ == "__main__":
    main()
