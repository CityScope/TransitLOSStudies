"""Per-city statistics for the combined map: writes `results/summary.json`."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional
import geopandas as gpd
import numpy as np
import pandas as pd
from transitlos.stats.equity import (
    weighted_mean,
)

from .column_names import (
    WEIGHT_COLUMN_CANDIDATES,
)
from .population import (
    _area_km2,
)


# Columns of the cross-city "Compare column" selector: names of pycensus `global_schema.json`; a city without one is left out of that ranking.
STATS_OVERVIEW_COLUMNS: tuple[tuple[str, str], ...] = (
    ("population", "Population"),
    ("lodes_wac_workplaces", "Workplaces"),
    ("pop_workplaces_total", "Population + workplaces"),
    ("pop_workplaces_density", "Population + workplaces density"),
)


# Cross-city relative columns, per cell then population-weighted per city (as pycensus `ColumnView`):
# `.density` = value / cell area (km2); `.share` = value / the city's own total of the column.
RELATIVE_STATS_BASE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("population", "Population"),
    ("lodes_wac_workplaces", "Workplaces"),
    ("pop_workplaces_total", "Population + workplaces"),
)


def _relative_column_stats_for_grid(grid: gpd.GeoDataFrame, population: np.ndarray) -> dict[str, float]:
    """Population-weighted mean of `<col>.share` and `<col>.density` for each base column present."""
    out: dict[str, float] = {}
    if grid is None:
        return out
    area_km2 = _area_km2(grid)
    for col, _label in RELATIVE_STATS_BASE_COLUMNS:
        if col not in grid.columns:
            continue
        values = pd.to_numeric(grid[col], errors="coerce").to_numpy(dtype=float)
        if values.size == 0:
            continue

        def _weighted_mean(per_cell: np.ndarray, key: str) -> None:
            """Store the population-weighted mean of a per-cell value."""
            if per_cell.size != population.size:
                return
            mask = np.isfinite(per_cell) & np.isfinite(population)
            weight_sum = float(np.nansum(population[mask])) if mask.any() else 0.0
            if weight_sum > 0:
                mean = float(np.average(per_cell[mask], weights=population[mask]))
            elif np.any(mask):
                mean = float(np.nanmean(per_cell[mask]))
            else:
                return
            if np.isnan(mean):
                return
            out[key] = mean

        # value / cell area (km2)
        if area_km2 is not None and area_km2.size == values.size:
            with np.errstate(divide="ignore", invalid="ignore"):
                density = np.where(area_km2 > 0, values / area_km2, np.nan)
            _weighted_mean(density, f"{col}.density")

        # value / this grid's total
        total = float(np.nansum(values))
        if total > 0:
            share = values / total
            _weighted_mean(share, f"{col}.share")
    return out


def _column_stats_for_grid(grid: gpd.GeoDataFrame, population: np.ndarray) -> dict[str, float]:
    """Population-weighted mean of each `STATS_OVERVIEW_COLUMNS` column of `grid`; plain mean if the weights are zero."""
    out: dict[str, float] = {}
    for col, _label in STATS_OVERVIEW_COLUMNS:
        if col not in grid.columns:
            continue
        values = pd.to_numeric(grid[col], errors="coerce").to_numpy(dtype=float)
        if values.size == 0:
            continue
        weight_sum = np.nansum(population) if population.size == values.size else 0.0
        if weight_sum and weight_sum > 0:
            mask = ~np.isnan(values) & ~np.isnan(population)
            if mask.any():
                mean = float(np.average(values[mask], weights=population[mask]))
            else:
                continue
        else:
            mean = float(np.nanmean(values)) if np.any(~np.isnan(values)) else None
            if mean is None:
                continue
        if np.isnan(mean):
            continue
        out[col] = mean
    return out


def _median_access_by_weight_for_grid(grid: gpd.GeoDataFrame, access: np.ndarray) -> dict[str, float]:
    """Weighted mean `level_of_service` for each `WEIGHT_COLUMN_CANDIDATES` column present on `grid`."""
    out: dict[str, float] = {}
    if grid is None:
        return out
    for col, _label in WEIGHT_COLUMN_CANDIDATES:
        if col not in grid.columns:
            continue
        weights = pd.to_numeric(grid[col], errors="coerce").to_numpy(dtype=float)
        if weights.size != access.size:
            continue
        # weighted means; the `*_median_access*` keys are what the combined map reads
        mean = weighted_mean(access, weights)
        if not np.isnan(mean):
            out[col] = mean
    return out


def write_city_summary(
    city_dir: Path,
    display_name: str,
    *,
    metro_access: np.ndarray,
    metro_population: np.ndarray,
    core_access: np.ndarray,
    core_population: np.ndarray,
    metro_grid: Optional[gpd.GeoDataFrame] = None,
    core_grid: Optional[gpd.GeoDataFrame] = None,
) -> dict:
    """Write `results/summary.json`, read by the combined multi-city map to rank cities.

    Keys: display_name, metro_median_access, core_median_access (population-weighted means, null if not
    computable), column_stats {metro, core} and, with grids, aoi_center and per-weight access.

    Args:
        city_dir: Folder of the city.
        display_name: Name shown.
        metro_access: Level of service per metro cell (0-100).
        metro_population: People per metro cell.
        core_access: Level of service per core cell.
        core_population: People per core cell.
        metro_grid: Metro h3 grid, for column statistics.
        core_grid: Core h3 grid.

    Returns:
        The written dict.
    """
    # weighted means despite the `metro_median*` names
    metro_median = weighted_mean(metro_access, metro_population)
    core_median = weighted_mean(core_access, core_population)
    # `aoi_center` (lon, lat): population-weighted centre of the metro cells, the city's marker; None without a grid
    aoi_center = None
    if metro_grid is not None and len(metro_grid) > 0:
        try:
            metro_4326 = metro_grid.to_crs(4326)
            pts = metro_4326.geometry.centroid
            weights = metro_4326["population"].to_numpy(dtype=float)
            weights = np.where(np.isfinite(weights) & (weights > 0), weights, 0.0)
            if weights.sum() > 0:
                cx = float(np.average(pts.x.to_numpy(), weights=weights))
                cy = float(np.average(pts.y.to_numpy(), weights=weights))
            else:
                minx, miny, maxx, maxy = metro_4326.total_bounds
                cx, cy = float((minx + maxx) / 2), float((miny + maxy) / 2)
            aoi_center = [cx, cy]
        except Exception:
            aoi_center = None
    summary = {
        "display_name": display_name,
        "aoi_center": aoi_center,
        "metro_median_access": None if np.isnan(metro_median) else metro_median,
        "core_median_access": None if np.isnan(core_median) else core_median,
        # by weight column, for the selectable-weight rank table (`population` included)
        "metro_median_access_by_weight": _median_access_by_weight_for_grid(metro_grid, metro_access),
        "core_median_access_by_weight": _median_access_by_weight_for_grid(core_grid, core_access),
        "column_stats": {
            "metro": {
                **(_column_stats_for_grid(metro_grid, metro_population) if metro_grid is not None else {}),
                **(_relative_column_stats_for_grid(metro_grid, metro_population) if metro_grid is not None else {}),
            },
            "core": {
                **(_column_stats_for_grid(core_grid, core_population) if core_grid is not None else {}),
                **(_relative_column_stats_for_grid(core_grid, core_population) if core_grid is not None else {}),
            },
        },
    }
    out_path = city_dir / "results" / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    return summary
