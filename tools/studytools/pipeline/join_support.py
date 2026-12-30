"""Cached census loads and checks around joining census polygons to the H3 grid; writes `<cache>/_loader_cache`."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from typing import Callable
from typing import Optional
import geopandas as gpd
import numpy as np
import pandas as pd

from ..config import CityConfig
from .base import (
    LOADER_SOURCE,
    _CENSUS_SKIP,
    _CROP_CTX,
    _H3_POP_LEVELS,
    _built_fractions,
)

SAME_STATION_M = 100.0


def _far_from(stations: pd.DataFrame, stops: pd.DataFrame, metres: float) -> np.ndarray:
    """Whether each station is further than ``metres`` from every stop."""
    from scipy.spatial import cKDTree

    k = np.cos(np.radians(float(stops["stop_lat"].mean())))
    at = lambda t: np.c_[t["stop_lon"].to_numpy(float) * k, t["stop_lat"].to_numpy(float)] * 111_195.0   # noqa: E731
    return cKDTree(at(stops)).query(at(stations))[0] > metres


def _stops_with_stop_table(city_dir: Path, config: CityConfig, stops: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Stops drawn on the map: every stop_id (`results/stops_by_id.parquet`, rebuilt if stale) plus scored stations it lacks.

    Falls back to the scored stations with route labels.
    """
    from transitlos.scoring.feed_scoring import add_route_labels, build_stop_table_file

    try:
        _stop_table = build_stop_table_file(city_dir, config)
    except Exception as _exc:  # noqa: BLE001 -- fall back to the scored stations rather than losing the map
        print(f"[pipeline:{config.key}] stop table failed ({type(_exc).__name__}: {str(_exc)[:100]}); drawing the scored stations")
        _stop_table = None
    if _stop_table is not None and len(_stop_table):
        # Rebuild a stale table; keep still-missing stations as own points.
        _missing = ~stops["parent_station"].astype(str).isin(set(_stop_table["parent_station"].astype(str)))
        if _missing.mean() > 0.02:
            print(f"[pipeline:{config.key}] stop table misses {int(_missing.sum())} of {len(stops)} stations -> rebuilding it")
            _stop_table = build_stop_table_file(city_dir, config, force=True)
            _missing = ~stops["parent_station"].astype(str).isin(set(_stop_table["parent_station"].astype(str)))
        _missing &= _far_from(stops, _stop_table, SAME_STATION_M)   # a station named after another of its stops is drawn already
        _extra = add_route_labels(stops[_missing].copy(), _gtfs_dirs(city_dir / "gtfs")) if _missing.any() else None
        stops = pd.concat([_stop_table, _extra], ignore_index=True) if _extra is not None and len(_extra) else _stop_table
        if _extra is not None and len(_extra):
            stops = gpd.GeoDataFrame(stops, geometry="geometry", crs=4326)
    else:
        stops = add_route_labels(stops, _gtfs_dirs(city_dir / "gtfs"))
    return stops


def _gtfs_dirs(gtfs_root: Path) -> list[str]:
    """List every immediate subdirectory of `gtfs_root` (one per GTFS feed)."""
    return [str(p) for p in sorted(gtfs_root.iterdir()) if p.is_dir()]


_GRID_RESCALE_WARN = 0.05   # = transitlos.access.grid_rules.GridRules.rescale_warn_share
#: built floor area per H3 cell of the current city (`_set_floor_area`): {"resolution", "cells" (sorted uint64), "res", "non" (m2)}
_FLOOR_AREA: dict = {}


def _remember_skip(config: CityConfig) -> None:
    """Store the census sources this run leaves out."""
    _CENSUS_SKIP.clear()
    _CENSUS_SKIP.update(getattr(config, "census_skip", ()) or ())


def _set_floor_area(config: CityConfig, aoi_gdf: gpd.GeoDataFrame, resolution: int, cache_dir: Path) -> None:
    """Keep the built floor area per H3 cell of `resolution` (cadaster, else GlobalBuildingAtlas) for the census spreading."""
    from pygeofeatures import buildings
    from pygeofeatures.buildings.metrics import cell_floor_area

    _FLOOR_AREA.clear()
    _H3_POP_LEVELS.clear()
    _CROP_CTX.update({"country": config.country, "cache_dir": cache_dir})
    try:
        b = buildings.load_buildings(config.country, aoi_gdf, cache_dir=cache_dir)
        cells, wr, wn = cell_floor_area(b, resolution)
        print(f"[pipeline:{config.key}] floor areas: {len(b):,} buildings ({', '.join(f'{k} {v:,}' for k, v in b['source'].value_counts().items())}), "
              f"{(wr.sum() + wn.sum()) / 1e6:,.1f} km2 in {len(cells):,} res-{resolution} cells")
        if len(cells):
            _FLOOR_AREA.update({"resolution": resolution, "cells": cells, "res": wr, "non": wn})
    except Exception as exc:  # noqa: BLE001 -- without floor areas the census is spread by WorldPop (logged)
        print(f"[pipeline:{config.key}] WARNING floor areas not available ({type(exc).__name__}: {str(exc)[:200]}) -- census spread by WorldPop")


def _inside_aoi_fraction(census_gdf: gpd.GeoDataFrame, aoi: gpd.GeoDataFrame) -> np.ndarray:
    """Share (0-1) of each census polygon inside the AOI, by residential built area; land area as fallback."""
    try:   # weighed by residential built area, as the census tables
        return _built_fractions(gpd.GeoSeries(census_gdf.geometry.to_crs(4326).to_numpy(), crs=4326), aoi.to_crs(4326).union_all())[0]
    except Exception as exc:  # noqa: BLE001 -- fall back to the land-area share below
        print(f"[pipeline] built-area crop failed ({type(exc).__name__}: {str(exc)[:100]}); area share used")
    try:
        import shapely

        utm = census_gdf.geometry.iloc[:1].set_crs(census_gdf.crs).estimate_utm_crs() if census_gdf.crs is not None else None
        g = census_gdf.geometry.to_crs(utm) if utm is not None else census_gdf.geometry
        a = aoi.to_crs(utm).union_all() if utm is not None else aoi.union_all()
        geoms = g.to_numpy()
        shapely.prepare(a)
        inside = shapely.contains(a, geoms)
        frac = np.where(inside, 1.0, 0.0)
        partial = np.flatnonzero(~inside & shapely.intersects(a, geoms))
        if len(partial):
            gp = geoms[partial]
            area = shapely.area(gp)
            inter = shapely.area(shapely.intersection(gp, a))
            frac[partial] = np.where(area > 0, np.clip(inter / np.where(area > 0, area, 1.0), 0.0, 1.0), 1.0)
            # A unit whose representative point is inside counts in full (coastal water).
            rep = shapely.point_on_surface(gp)
            frac[partial] = np.where(shapely.contains(a, rep), 1.0, frac[partial])
        return frac
    except Exception as exc:  # noqa: BLE001 -- never block the join
        print(f"[pipeline] AOI fraction of census polygons not computed: {type(exc).__name__}: {str(exc)[:100]}")
        return np.ones(len(census_gdf))


def _residual_backfill(current: np.ndarray, empty: np.ndarray, h3_row: np.ndarray, poly_row: np.ndarray, poly_total: np.ndarray, cell_pop: np.ndarray) -> np.ndarray:
    """Values for still-empty cells from a coarser level: polygon total x the cell's WorldPop share, capped at the unplaced residual.

    NumPy, or CuPy for large joins; NaN where a cell gets nothing.
    """
    from geohierarchy._backend import array_module, to_numpy

    import pandas as pd

    stride = int(poly_row.max()) + 1 if len(poly_row) else 1
    key = pd.unique(h3_row.astype(np.int64) * stride + poly_row.astype(np.int64))   # one entry per (cell, polygon), hash-based
    cell, poly = key // stride, key % stride
    xp = array_module(len(cell))
    cell_x, poly_x = xp.asarray(cell), xp.asarray(poly)
    n_poly = int(poly.max()) + 1 if len(poly) else 0
    empty_x = xp.asarray(empty)[cell_x]
    have = xp.where(empty_x, 0.0, xp.nan_to_num(xp.asarray(current)[cell_x]))
    pop = xp.where(empty_x, xp.nan_to_num(xp.asarray(cell_pop)[cell_x]), 0.0)
    placed = xp.bincount(poly_x, weights=have, minlength=n_poly)
    # Polygon total x own share of all its cells; the rest goes to the AOI-wide rescale (avoids dumping it on water).
    w_all = xp.nan_to_num(xp.asarray(cell_pop)[cell_x])
    pop_all = xp.bincount(poly_x, weights=w_all, minlength=n_poly)
    n_all = xp.bincount(poly_x, minlength=n_poly).astype(xp.float64)
    total = xp.nan_to_num(xp.asarray(poly_total[:n_poly] if len(poly_total) >= n_poly else np.pad(poly_total, (0, n_poly - len(poly_total)))))
    resid = xp.maximum(total - placed, 0.0)
    share = xp.where(pop_all[poly_x] > 0, pop / xp.where(pop_all[poly_x] > 0, pop_all[poly_x], 1.0), 1.0 / xp.where(n_all[poly_x] > 0, n_all[poly_x], 1.0))
    share = xp.where(empty_x, share, 0.0)
    give = xp.bincount(poly_x, weights=share, minlength=n_poly) * total   # taken by the empty cells
    cap = xp.where(give > resid, resid / xp.where(give > 0, give, 1.0), 1.0)   # capped at the residual
    val = xp.where(empty_x, total[poly_x] * share * cap[poly_x], 0.0)
    per_cell = to_numpy(xp.bincount(cell_x, weights=val, minlength=len(current)))
    got = to_numpy(xp.bincount(cell_x, weights=empty_x.astype(xp.float64), minlength=len(current))) > 0
    return np.where(got, per_cell, np.nan)


def _pycensus_stamp() -> str:
    """Newest mtime and file count of the installed pycensus code and json."""
    import pycensus

    root, newest, n = Path(pycensus.__file__).resolve().parent, 0.0, 0
    stack = [str(root)]
    while stack:
        for e in os.scandir(stack.pop()):
            if e.is_dir(follow_symlinks=False):
                if e.name != "__pycache__":
                    stack.append(e.path)
            elif e.name.endswith((".py", ".json")):
                newest, n = max(newest, e.stat().st_mtime), n + 1
    return f"{newest:.0f}-{n}"


def _cached_census_load(
    loader: Callable, aoi: gpd.GeoDataFrame, states_arg: Any, level: str, cache_dir: Path, prefix: str,
) -> gpd.GeoDataFrame:
    """`loader(...)` with its result cached as GeoParquet; CS_LOADER_CACHE=0 bypasses it.

    The key covers AOI, level, states, loader, its source file and the pycensus code state.
    """
    import hashlib
    import inspect

    if os.environ.get("CS_LOADER_CACHE", "1") == "0":
        return loader(aoi=aoi, states=states_arg, level=level, cache_dir=str(cache_dir))
    try:
        key = hashlib.sha1("|".join([prefix, str(level), str(states_arg), getattr(loader, "__module__", "") + "." + getattr(loader, "__qualname__", ""), _pycensus_stamp(),
                                     hashlib.sha1(Path(inspect.getsourcefile(loader)).read_bytes()).hexdigest(),
                                     hashlib.sha1(aoi.to_crs(4326).union_all().wkb).hexdigest()]).encode()).hexdigest()[:16]
        path = Path(cache_dir) / "_loader_cache" / f"{prefix}{level}_{key}.parquet"
        if path.is_file():
            gdf = gpd.read_parquet(path)
            print(f"[pipeline] {prefix}{level}: census loader result from cache ({len(gdf):,} rows)")
            return gdf
    except Exception as exc:  # noqa: BLE001
        print(f"[pipeline] loader cache unavailable: {type(exc).__name__}: {str(exc)[:80]}")
        path = None
    gdf = loader(aoi=aoi, states=states_arg, level=level, cache_dir=str(cache_dir))
    if path is not None and gdf is not None and not gdf.empty:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            gdf.to_parquet(str(path) + ".tmp")
            os.replace(str(path) + ".tmp", path)
        except Exception as exc:  # noqa: BLE001
            print(f"[pipeline] loader result not cached: {type(exc).__name__}: {str(exc)[:80]}")
    return gdf


def _source_left_out(loader: Callable) -> Optional[str]:
    """Census source key of `loader` if the run leaves it out, else None (`elections` covers every election source)."""
    key = LOADER_SOURCE.get(getattr(loader, "__name__", ""))
    if key and (key in _CENSUS_SKIP or (key.startswith("elections") and "elections" in _CENSUS_SKIP)):
        return key
    return None
