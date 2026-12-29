"""Scoring of the US counties, one by one, with ``transitlos.access.chunk_run`` (reach 20 km, margin half of it).

    python county_run.py national              # once: stations and profiles of all feeds -> us_counties/results/national/
    python county_run.py levels                # route levels per route, stop and station
    python county_run.py merge [state geoid]   # final cells of the counties whose neighbours' parts exist

``part(folder)``, called per county after its pipeline, writes ``<folder>/scoring/part.parquet``.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import geopandas as gpd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_state import ABBR, ROOT, STATES, US_GTFS, slug  # noqa: E402

if TYPE_CHECKING:
    from shapely.geometry.base import BaseGeometry

NATIONAL = HERE / "results" / "national"
RES = 10


def log(msg: str, t0: list[float] = [time.time()]) -> None:
    """Prints ``msg`` with the seconds since import."""
    print(f"[{time.time() - t0[0]:7.1f}s] {msg}", flush=True)


MAX_FEEDS = 12   # regions with more feeds are halved (memory)


def regions_of(area: BaseGeometry, depth: int = 0) -> list[tuple[list[Path], gpd.GeoDataFrame]]:
    """``[(feed folders, area)]`` of a state: whole when it has few feeds, else halved across the longer side, recursively."""
    from shapely.geometry import box

    from transitlos.transit.feed_select import feeds_for_area

    dirs = feeds_for_area([US_GTFS], area)
    if not dirs:
        return []
    if len(dirs) <= MAX_FEEDS or depth >= 6:
        return [(dirs, gpd.GeoDataFrame(geometry=[area], crs=4326))]
    x0, y0, x1, y1 = area.bounds
    if x1 - x0 >= y1 - y0:
        m = (x0 + x1) / 2
        halves = [box(x0, y0, m, y1), box(m, y0, x1, y1)]
    else:
        m = (y0 + y1) / 2
        halves = [box(x0, y0, x1, m), box(x0, m, x1, y1)]
    out = []
    for h in halves:
        g = area.intersection(h)
        if not g.is_empty:
            out += regions_of(g, depth + 1)
    return out


def national() -> int:
    """The stations and profiles of the feeds of every state (the area of each state; a station is kept once), saved to ``NATIONAL``."""
    from transitlos.access import core, station_table
    from transitlos.scoring import params as sc

    regions = []
    for state in ABBR:
        f = ROOT / "cache" / "us_boundaries" / state.replace(" ", "") / "state.geoparquet"
        if not f.exists():
            continue
        r = regions_of(gpd.read_parquet(f).to_crs(4326).union_all())
        log(f"{state}: {len(r)} regions, {sum(len(d) for d, _ in r)} feed uses")
        regions += r
    st, prof, cut = station_table.build(regions, core.Config.us(), sc.DEFAULT, log=log)
    station_table.save(NATIONAL, st, prof, cut)
    log(f"national: {len(st)} stations")
    return len(st)


def levels() -> None:
    """Writes the route levels of the feeds of the national table.

    ``routes.parquet``, ``stops.parquet`` and the ``route_levels`` column of ``stations.parquet`` (levels of the stops within 150 m).
    Local: 75 % of the stops in one county; interregional: stops in 3 or more states; else regional.
    """
    import pandas as pd
    from pyGTFSHandler.analysis.route_levels import route_levels
    from transitlos.access import station_table
    from transitlos.transit.feed_select import feeds_for_area

    counties, states, dirs = [], [], set()
    for state in ABBR:
        d = ROOT / "cache" / "us_boundaries" / state.replace(" ", "")
        if (d / "state.geoparquet").exists():
            counties.append(gpd.read_parquet(d / "county.geoparquet")[["GEOID", "geometry"]])
            s = gpd.read_parquet(d / "state.geoparquet")[["GEOID", "geometry"]]
            states.append(s)
            dirs.update(feeds_for_area([US_GTFS], s.to_crs(4326).union_all()))
    counties = gpd.GeoDataFrame(pd.concat(counties), crs=counties[0].crs)
    states = gpd.GeoDataFrame(pd.concat(states), crs=states[0].crs)
    routes, stops = [], []
    for i, d in enumerate(sorted(dirs)):
        try:
            r, s = route_levels(d, counties, "GEOID", states, "GEOID")
        except Exception as exc:  # noqa: BLE001
            log(f"{d.name}: route levels failed: {exc}")
            continue
        routes.append(r.assign(feed=d.name))
        stops.append(s.assign(feed=d.name))
        if i % 25 == 0:
            log(f"levels {i + 1}/{len(dirs)} feeds")
    routes, stops = pd.concat(routes, ignore_index=True), pd.concat(stops, ignore_index=True)
    routes.to_parquet(NATIONAL / "routes.parquet")
    stops.to_parquet(NATIONAL / "stops.parquet")
    st = station_table.attach_levels(pd.read_parquet(NATIONAL / "stations.parquet").drop(columns=["route_levels"], errors="ignore"), stops, 150.0, 5070)
    tmp = NATIONAL / "stations.tmp.parquet"
    st.to_parquet(tmp)
    tmp.replace(NATIONAL / "stations.parquet")
    log(f"levels: {len(routes)} routes {routes.route_level.value_counts().to_dict()}; {int((st.route_levels != '').sum())} of {len(st)} stations with levels")


def part(folder: Path) -> int:
    """Writes the candidate lists of one county; returns the number of cells."""
    from transitlos.access import chunk_run, core, station_table
    from transitlos.scoring import params as sc

    st, prof = station_table.load(NATIONAL)
    p = chunk_run.run_part(folder, st, prof, core.Config.us(), sc.DEFAULT, RES)
    log(f"{Path(folder).name}: part with {len(p.cells)} cells")
    return len(p.cells)


def county_folders() -> list[Path]:
    """County folders that have an area file."""
    return sorted(p.parent for p in STATES.glob("*/counties/*/aoi.gpkg"))


def neighbours(folder: Path, all_folders: list[Path]) -> list[Path]:
    """County folders whose area box meets this county's (itself included)."""
    from pyogrio import read_info

    def box(f: Path) -> tuple:
        """Bounds of a county area file."""
        return read_info(f / "aoi.gpkg")["total_bounds"]

    a = box(folder)
    out = []
    for f in all_folders:
        b = box(f)
        if b[0] <= a[2] and b[2] >= a[0] and b[1] <= a[3] and b[3] >= a[1]:
            out.append(f)
    return out


def ready(folders: list[Path]) -> bool:
    """True if every county has its part or no transit."""
    return all((f / "scoring" / "part.parquet").exists() or (f / "no_transit.txt").exists() for f in folders)


def merge(folder: Path, all_folders: list[Path] | None = None, force: bool = False) -> dict | None:
    """Writes the final cells of a county from its neighbours' parts.

    Args:
        folder: County folder.
        all_folders: All county folders; listed if None.
        force: Merge even if a neighbour is not ready.

    Returns:
        Run info, or None if the neighbours are not ready.
    """
    from transitlos.access import chunk_run, core, station_table
    from transitlos.scoring import params as sc

    all_folders = all_folders or county_folders()
    near = neighbours(folder, all_folders)
    if not force and not ready(near):
        return None
    _, prof = station_table.load(NATIONAL)
    info = chunk_run.run_merge(folder, near, prof, core.Config.us(), sc.DEFAULT, RES)
    log(f"{folder.name}: {info['cells']} cells, {len(info['neighbours'])} parts")
    return info


def main() -> None:
    """Command line."""
    cmd = sys.argv[1]
    if cmd == "national":
        national()
    elif cmd == "levels":
        levels()
    elif cmd == "merge":
        allf = county_folders()
        if len(sys.argv) > 3:
            merge(STATES / slug(sys.argv[2]) / "counties" / sys.argv[3], allf)
        else:
            for f in allf:
                if (f / "scoring" / "part.parquet").exists() and not (f / "scoring" / "cell_stops.parquet").exists():
                    merge(f, allf)


if __name__ == "__main__":
    main()
