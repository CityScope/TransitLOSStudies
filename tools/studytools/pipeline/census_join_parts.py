"""Steps of the census polygon to cell join: candidate cells, shares, apportionment and final rescale."""
from __future__ import annotations

import os
import time as _time_mod
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import geopandas as gpd
import numpy as np
import pandas as pd
from pycensus import resample as _resample

from .base import (
    WORKPLACES_COLUMN_CANDIDATES,
    _H3_POP_LEVELS,
    _is_activity_column,
    _is_building_stock_col,
    _is_rate_col,
    _scatter_by_cell,
)
from .join_support import (
    _FLOOR_AREA,
    _GRID_RESCALE_WARN,
    _cached_census_load,
    _inside_aoi_fraction,
    _residual_backfill,
)


@dataclass
class _CandidateCells:
    """Cells a census polygon can be split over, with their weights."""

    grid_ids: np.ndarray
    universe: np.ndarray
    group_w: dict
    w_tot: np.ndarray
    grid_row_of_uni: np.ndarray
    uni_pts: gpd.GeoDataFrame


@dataclass
class _LevelCells:
    """Cell to polygon pairs of one level and each pair's share of its polygon."""

    p_row: np.ndarray
    h3_row: np.ndarray
    poly_row: np.ndarray
    on_grid: np.ndarray
    n_in: np.ndarray
    n_poly: int
    inside_frac: np.ndarray
    shares: dict
    w_pop_res: Optional[np.ndarray]


def _is_workplaces(col: str) -> bool:
    """Whether a column counts workplaces."""
    return col in WORKPLACES_COLUMN_CANDIDATES or col.startswith("lodes_wac_") or col.endswith(("Workplaces", "_workplaces_total", "workplaces")) or "workplaces" in col.lower()


def _candidate_cells(h3_grid: gpd.GeoDataFrame) -> _CandidateCells:
    """Street cells plus building cells, weighted by floor area or else population.

    A polygon's counts go to the cells whose centre it holds (rule of `transitlos.access.grid_rules`); only grid cells are kept.
    """
    import h3ronpy
    from h3ronpy.vector import cells_to_coordinates

    grid_ids = np.asarray(h3ronpy.cells_parse(h3_grid["h3_cell"].astype(str).tolist())).astype(np.uint64)
    fa = _FLOOR_AREA if _FLOOR_AREA.get("resolution") is not None and len(grid_ids) and _FLOOR_AREA["resolution"] == int(h3ronpy.cells_resolution(grid_ids[:1])[0].as_py()) else {}
    if fa:
        universe = np.union1d(grid_ids, fa["cells"])
        w_res = np.zeros(len(universe)); w_non = np.zeros(len(universe))
        ix = np.searchsorted(universe, fa["cells"]); w_res[ix] = fa["res"]; w_non[ix] = fa["non"]
    else:
        universe = np.unique(grid_ids)
        wp = np.zeros(len(universe)); wp[np.searchsorted(universe, grid_ids)] = np.nan_to_num(pd.to_numeric(h3_grid["population"], errors="coerce").to_numpy(float))
        w_res = w_non = wp
    grid_row_of_uni = np.full(len(universe), -1, np.int64)
    grid_row_of_uni[np.searchsorted(universe, grid_ids)] = np.arange(len(grid_ids))
    co = cells_to_coordinates(universe)
    uni_pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(np.asarray(co.column("lng")), np.asarray(co.column("lat"))), crs=4326)
    w_tot = w_res + w_non if fa else w_res
    group_w = {"res": w_res, "non": w_non}

    return _CandidateCells(grid_ids, universe, group_w, w_tot, grid_row_of_uni, uni_pts)


def _median_area_km2(g: gpd.GeoDataFrame) -> float:
    """Median unit area in km2, inf when it cannot be computed."""
    try:
        return float(g.to_crs(6933).geometry.area.median())
    except Exception:  # noqa: BLE001 - a level without usable geometry goes last
        return float("inf")


def _load_levels(
    loader: Callable, aoi: gpd.GeoDataFrame, states_arg: Optional[list], levels: tuple, cache_dir: Path, prefix: str
) -> dict:
    """Load every level that is available.

    Args:
        loader: Census loader.
        aoi: Study area.
        states_arg: Regions for the loader, or None.
        levels: Levels to load.
        cache_dir: Cache folder.
        prefix: Source column prefix.

    Returns:
        Level name to non-empty polygons.
    """
    loaded: dict = {}
    for level in levels:
        try:
            g0 = _cached_census_load(loader, aoi, states_arg, level, cache_dir, prefix)
        except Exception as exc:  # pragma: no cover - network/data availability varies per level
            print(f"[pipeline] skipping {prefix}level {level!r}: {exc}")
            continue
        if g0.empty:
            continue
        loaded[level] = g0.reset_index(drop=True)
    return loaded


def _share_of(w: np.ndarray, uni_row: np.ndarray, poly_row: np.ndarray, n_poly: int) -> np.ndarray:
    """Each pair's share of its polygon's weight, NaN where the polygon has none."""
    wc = np.nan_to_num(w[uni_row])
    tot = np.bincount(poly_row, weights=wc, minlength=n_poly)[poly_row]
    return np.where(tot > 0, wc / np.where(tot > 0, tot, 1.0), np.nan)


def _locate_cells(
    census_gdf: gpd.GeoDataFrame, cells: _CandidateCells, aoi: gpd.GeoDataFrame, prefix: str, level: str, best_pop: Optional[np.ndarray]
) -> _LevelCells:
    """Assign candidate cells to the level's polygons and compute their shares.

    Args:
        census_gdf: The level's polygons.
        cells: Candidate cells.
        aoi: Study area.
        prefix: Source column prefix.
        level: Census level.
        best_pop: People per grid row from a finer level, or None.

    Returns:
        The cell to polygon pairs.
    """
    grid_ids, universe, group_w, w_tot = cells.grid_ids, cells.universe, cells.group_w, cells.w_tot
    grid_row_of_uni, uni_pts = cells.grid_row_of_uni, cells.uni_pts
    import h3ronpy

    pts = uni_pts.to_crs(census_gdf.crs)
    _tj = _time_mod.time()
    joined = gpd.sjoin(pts, census_gdf[["geometry"]], how="inner", predicate="within")
    joined = joined[~joined.index.duplicated()]
    print(f"[TIMING] census join {prefix}{level}: point-in-polygon sjoin of {len(pts):,} candidate cell centres x {len(census_gdf):,} polygons took {_time_mod.time()-_tj:.1f}s")
    uni_row = joined.index.to_numpy()
    poly_row = joined["index_right"].to_numpy().astype(int)
    n_poly = len(census_gdf)
    inside_frac = _inside_aoi_fraction(census_gdf, aoi)
    n_in = np.bincount(poly_row, minlength=n_poly)
    try:  # report only (docs/COLUMN_NAMES.md section 7)
        from geohierarchy.assignment import choose_method

        _m = choose_method(int(h3ronpy.cells_resolution(grid_ids[:1])[0].as_py()), census_gdf)
        print(f"[pipeline] assignment {prefix}{level}: {_m['method']} -- {_m['reason']}")
    except Exception as exc:  # report only
        print(f"[pipeline] assignment {prefix}{level}: not evaluated ({exc})")
    s_all = _share_of(w_tot, uni_row, poly_row, n_poly)
    s_all = np.where(np.isnan(s_all), 1.0 / n_in[poly_row], s_all)
    shares = {g: np.where(np.isnan(sg := _share_of(w, uni_row, poly_row, n_poly)), s_all, sg) for g, w in group_w.items()}
    g_row = grid_row_of_uni[uni_row]
    on_grid = g_row >= 0
    h3_row, p_row = g_row[on_grid], poly_row[on_grid]
    w_pop_res = None  # people placed by a finer level
    print(f"[pipeline] census weights {prefix}{level}: {'people placed by a finer level' if best_pop is not None else 'built floor area (finest level)'} ({n_poly:,} polygons, {len(universe):,} candidate cells)", flush=True)
    if best_pop is not None:
        w_pop = np.zeros(len(universe)); okg = grid_row_of_uni >= 0; w_pop[okg] = best_pop[grid_row_of_uni[okg]]
        sp = _share_of(w_pop, uni_row, poly_row, n_poly)
        w_pop_res = np.where(np.isnan(sp), shares["res"], sp)
    return _LevelCells(p_row, h3_row, poly_row, on_grid, n_in, n_poly, inside_frac, shares, w_pop_res)


def _label_resolution(
    h3_grid: gpd.GeoDataFrame, census_gdf: gpd.GeoDataFrame, pairs: _LevelCells, prefix: str, level: str, rules: object
) -> None:
    """Write the source resolution label of each cell, unless STUDY_RESOLUTION=0.

    Args:
        h3_grid: Cells, changed in place.
        census_gdf: The level's polygons.
        pairs: Cell to polygon pairs.
        prefix: Source column prefix.
        level: Census level.
        rules: `geohierarchy.resolution.ResolutionRules` or None.
    """
    h3_row, p_row = pairs.h3_row, pairs.p_row
    if os.environ.get("STUDY_RESOLUTION", "1") != "0":  # finest level reaching a cell wins
        try:
            from pygeofeatures import urbanization

            lab = urbanization.polygon_resolution(census_gdf, rules=rules)
            rcol = f"{prefix}resolution"
            cur = h3_grid[rcol].to_numpy(np.int8).copy() if rcol in h3_grid.columns else np.full(len(h3_grid), -1, np.int8)
            unset = cur[h3_row] < 0
            cur[h3_row[unset]] = lab[p_row][unset]
            h3_grid[rcol] = cur
            print(f"[pipeline] resolution {prefix}{level}: " + ", ".join(f"{n} {int((lab == k).sum()):,}" for k, n in __import__("geohierarchy.resolution", fromlist=["NAMES"]).NAMES.items()) + " polygons")
        except Exception as exc:  # the label is optional
            print(f"[pipeline] resolution {prefix}{level}: not computed ({exc})")


def _set_source_population(h3_grid: gpd.GeoDataFrame, census_gdf: gpd.GeoDataFrame, pairs: _LevelCells) -> Optional[str]:
    """Set `_source_population` (people of the cell's unit) and return the level's population column."""
    h3_row, p_row = pairs.h3_row, pairs.p_row
    pop_src = next((c for c in census_gdf.columns if c.lower().endswith("population") and not c.lower().startswith(("female", "male", "adult", "under", "over"))), None)
    if pop_src is not None:  # used by `_prune_cells_without_people`
        src = pd.to_numeric(census_gdf[pop_src], errors="coerce").to_numpy(dtype=float)[p_row]
        if "_source_population" not in h3_grid.columns:
            h3_grid["_source_population"] = np.nan
        cur = h3_grid["_source_population"].to_numpy(dtype=float).copy()
        fill = np.isnan(cur[h3_row])
        cur[h3_row[fill]] = src[fill]
        h3_grid["_source_population"] = cur
    return pop_src


def _apportion_columns(
    h3_grid: gpd.GeoDataFrame, census_gdf: gpd.GeoDataFrame, pairs: _LevelCells, cells: _CandidateCells,
    best_pop: Optional[np.ndarray], targets: dict, keep_columns: set, prefix: str, level: str,
) -> None:
    """Split the level's kept columns over the cells; finer levels already written are kept.

    Args:
        h3_grid: Cells, changed in place.
        census_gdf: The level's polygons.
        pairs: Cell to polygon pairs.
        cells: Candidate cells.
        best_pop: People per grid row from a finer level, or None.
        targets: Count column to AOI total, filled in place.
        keep_columns: Prefixed columns to keep.
        prefix: Source column prefix.
        level: Census level.
    """
    p_row, h3_row, poly_row, on_grid = pairs.p_row, pairs.h3_row, pairs.poly_row, pairs.on_grid
    n_in, inside_frac, shares, w_pop_res = pairs.n_in, pairs.inside_frac, pairs.shares, pairs.w_pop_res
    from ..h3_population import log_roadless

    n_unmatched = int((n_in == 0).sum())
    group_w, grid_row_of_uni = cells.group_w, cells.grid_row_of_uni
    for col in census_gdf.columns:
        # Prefixed names are used here, so a bare `population` never hits the grid's WorldPop one.
        keep_col = col if col.startswith(prefix) else f"{prefix}{col}"
        if keep_col not in keep_columns:
            continue
        is_rate = _is_rate_col(keep_col)
        # A source can publish None (object dtype).
        poly_vals = pd.to_numeric(census_gdf[col], errors="coerce").to_numpy(dtype=float)
        if is_rate:
            pair_values = poly_vals[p_row]
        else:
            # Only the part inside the AOI counts.
            sh = shares["non" if _is_workplaces(keep_col) else "res"][on_grid]
            if _resample.weight_of(keep_col) == "area":  # area-weighted column: equal split
                sh = (1.0 / np.maximum(n_in, 1))[p_row]
            elif w_pop_res is not None and not _is_workplaces(keep_col):  # resident columns follow the finer level
                sh = w_pop_res[on_grid]
            pair_values = poly_vals[p_row] * sh * inside_frac[p_row]
            if keep_col not in targets:
                targets[keep_col] = float(np.nansum(poly_vals * inside_frac))
                if keep_col == f"{prefix}population":  # level the cells were built from
                    _H3_POP_LEVELS.append((prefix, level, targets[keep_col]))
                if _is_activity_column(keep_col, prefix):
                    lost = float(np.nansum((poly_vals * inside_frac)[n_in == 0]))
                    off = float(np.nansum(poly_vals[poly_row] * shares["non" if _is_workplaces(keep_col) else "res"] * inside_frac[poly_row])) - float(np.nansum(pair_values))
                    if targets[keep_col] > 0:
                        log_roadless(f"{prefix}{level}", keep_col, targets[keep_col], lost + max(off, 0.0), 0.0, 0.0, 0.0, rescaled_to=targets[keep_col],
                                     how=f"in {n_unmatched} polygons holding no cell centre and in buildings away from the streets")
        # All-NaN stays NaN so a coarser level can fill it.
        values = _scatter_by_cell(h3_row, pair_values, len(h3_grid), is_rate)
        if keep_col not in h3_grid.columns:
            h3_grid[keep_col] = values
        else:
            # Empty cells take this level; counts only its residual, never twice the mass.
            missing = h3_grid[keep_col].isna().to_numpy()
            if not is_rate:
                gw = group_w["non" if _is_workplaces(keep_col) else "res"]
                cw = np.zeros(len(h3_grid)); cw[grid_row_of_uni[grid_row_of_uni >= 0]] = gw[grid_row_of_uni >= 0]
                if best_pop is not None and not _is_workplaces(keep_col):  # residual follows the people
                    cw = np.maximum(best_pop, 0.0)
                values = _residual_backfill(h3_grid[keep_col].to_numpy(dtype=float), missing, h3_row, p_row, poly_vals * inside_frac, cw)
            h3_grid.loc[missing, keep_col] = values[missing]


def _rescale_to_targets(h3_grid: gpd.GeoDataFrame, targets: dict, prefix: str) -> None:
    """Scale resident and job counts, one factor each, to the AOI totals (cells changed in place)."""
    # What no grid cell received goes back with one factor per group.
    from ..h3_population import record_rescale

    count_cols = [c for c in targets if c in h3_grid.columns and not _is_building_stock_col(c)]
    for grp, cols in (("residents", [c for c in count_cols if not _is_workplaces(c)]), ("workplaces", [c for c in count_cols if _is_workplaces(c)])):
        if not cols:
            continue
        anchor = max(cols, key=lambda c: targets[c])
        placed = float(np.nansum(h3_grid[anchor].to_numpy(dtype=float)))
        if targets[anchor] <= 0 or placed <= 0:
            continue
        f = targets[anchor] / placed
        share = (targets[anchor] - placed) / targets[anchor]
        msg = f"[rescale] {prefix}{grp}: {targets[anchor] - placed:,.0f} of {targets[anchor]:,.0f} {anchor} ({share:.1%}) not on a street cell -- factor {f:.4f} on {len(cols)} columns"
        print(("WARNING " if abs(share) > _GRID_RESCALE_WARN else "") + msg)
        record_rescale("census join (street cells)", f"{prefix}{grp}", anchor, targets[anchor], placed, f, cols)
        for c in cols:
            h3_grid[c] = h3_grid[c].to_numpy(dtype=float) * f
