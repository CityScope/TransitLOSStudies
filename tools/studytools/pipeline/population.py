"""Population and density columns of the H3 cells."""
from __future__ import annotations

from pathlib import Path
from typing import Optional
import geopandas as gpd
import h3
import numpy as np
import pandas as pd
import polars as pl

from ..config import CityConfig
from .base import (
    CENSUS_RESIDENTS_COLUMN,
    DEVELOPMENT_H3_RESOLUTION,
    JOBS_COLUMN_CANDIDATES,
    _census_population_column,
    _is_building_stock_col,
    _is_rate_col,
    _nan_or_null,
)
from .column_names import (
    GLOBAL_POP_AND_WORKPLACES_COLUMN,
    GLOBAL_WORKPLACES_COLUMN,
    POP_JOBS_DENSITY_COLUMN,
    POP_JOBS_TOTAL_COLUMN,
    WORLDPOP_ONLY_POPULATION_CITIES,
    WORLDPOP_RESIDENTS_COLUMN,
    _census_columns,
    _population_column,
    _worldpop_population_column,
    jobs_column,
)
from .gba import (
    GBA_POPULATION_COLUMN,
)
from .join_support import (
    _FLOOR_AREA,
)
from .worldpop import (
    _POP_RASTER,
    _raster_value_at_cells,
)


def force_development_resolution(h3_by_resolution: dict, resolution: int = DEVELOPMENT_H3_RESOLUTION) -> None:
    """Keep `equity_flag` only on the resolution-9 grid (`DEVELOPMENT_H3_RESOLUTION`). In place; no-op without that grid."""
    if resolution not in h3_by_resolution or "equity_flag" not in h3_by_resolution[resolution].columns:
        return
    for res, g in list(h3_by_resolution.items()):
        if res != resolution and "equity_flag" in g.columns:
            h3_by_resolution[res] = g.drop(columns="equity_flag")


def _census_total_from_sexes(df: gpd.GeoDataFrame | pl.DataFrame) -> Optional[np.ndarray]:
    """Census residents as male + female; None unless both exist and the sum differs from a WorldPop copy."""
    import numpy as np

    if df is None or "malePopulation" not in df.columns or "femalePopulation" not in df.columns:
        return None
    total = df["malePopulation"].to_numpy(dtype=float) + df["femalePopulation"].to_numpy(dtype=float)
    return total if np.isfinite(total).any() and np.nansum(total) > 0 else None


def _use_census_sexes_total(frames: list) -> None:
    """Replace a missing or WorldPop-copied `census_residents` with male + female and recompute the four difference columns."""
    import numpy as np

    new = ("population_overestimation_vs_census", "population_underestimation_vs_census", "worldpop_overestimation_share", "worldpop_underestimation_share")
    for k, df in list(frames.items()):
        if df is None or "worldpop_residents" not in df.columns:
            continue
        wp = df["worldpop_residents"].to_numpy(dtype=float)
        cur = df["census_residents"].to_numpy(dtype=float) if "census_residents" in df.columns else None
        if cur is not None and not np.allclose(np.nan_to_num(cur), np.nan_to_num(wp)):
            continue
        census = _census_total_from_sexes(df)
        if census is None:
            continue
        out = df.copy()
        out["census_residents"] = census
        census = np.nan_to_num(np.asarray(census, dtype=float))   # no census value = census 0 for the difference columns
        over, under = np.maximum(0.0, wp - census), np.maximum(0.0, census - wp)
        out[new[0]], out[new[1]] = over, under
        out[new[2]] = np.where(wp != 0, over / np.where(wp != 0, wp, 1.0), 0.0)
        out[new[3]] = np.where(census != 0, under / np.where(census != 0, census, 1.0), 0.0)
        frames[k] = out


def _population_follows_census(frames: list, city_key: str) -> None:
    """Take the census population where `census_residents` is only a copy of `worldpop_residents`."""
    import numpy as np

    if city_key in WORLDPOP_ONLY_POPULATION_CITIES:
        return
    for k, df in list(frames.items()):
        if df is None or "census_residents" not in df.columns or "worldpop_residents" not in df.columns:
            continue
        col = _census_population_column(df)
        if col is None or col == "population" or col not in df.columns:
            continue
        cur, wp = np.nan_to_num(df["census_residents"].to_numpy(dtype=float)), np.nan_to_num(df["worldpop_residents"].to_numpy(dtype=float))
        new = df[col].to_numpy(dtype=float)
        if not np.allclose(cur, wp, rtol=1e-6, atol=1e-6) or np.allclose(np.nan_to_num(new), wp, rtol=1e-6, atol=1e-6) or not np.nansum(new) > 0:
            continue
        df = df.copy()
        df["census_residents"] = new
        df["population"] = new
        if "area_m2" in df.columns and "pop_density" in df.columns:
            df["pop_density"] = new / (df["area_m2"].to_numpy(dtype=float) / 1e6)
        frames[k] = df


def _sexes_from_ratio(frames: list) -> None:
    """Israel (CBS): derive male / female from `cbs_sexRatio` and the population where the counts are missing."""
    import numpy as np

    for k, df in list(frames.items()):
        if df is None or "cbs_sexRatio" not in df.columns or "population" not in df.columns:
            continue
        r = df["cbs_sexRatio"].to_numpy(dtype=float)
        pop = df["population"].to_numpy(dtype=float)
        have = np.nan_to_num(df["malePopulation"].to_numpy(dtype=float) if "malePopulation" in df.columns else np.zeros(len(df))) + np.nan_to_num(df["femalePopulation"].to_numpy(dtype=float) if "femalePopulation" in df.columns else np.zeros(len(df)))
        need = np.isfinite(r) & (r > 0) & np.isfinite(pop) & (pop > 0) & (have <= 0)
        nodata = ~np.isfinite(r) & np.isfinite(pop) & (pop > 0) & (have <= 0)   # no sex ratio: unknown, not zero
        if not need.any() and not nodata.any():
            continue
        df = df.copy()
        for _c in ("malePopulation", "femalePopulation", "male_share", "female_share"):
            if _c in df.columns and nodata.any():
                df.loc[nodata, _c] = np.nan
        if not need.any():
            frames[k] = df
            continue
        df.loc[need, "malePopulation"] = pop[need] * r[need] / (100.0 + r[need])
        df.loc[need, "femalePopulation"] = pop[need] * 100.0 / (100.0 + r[need])
        for sh, col in (("male_share", "malePopulation"), ("female_share", "femalePopulation")):
            if sh in df.columns:
                df.loc[need, sh] = df.loc[need, col].to_numpy(dtype=float) / pop[need]
        frames[k] = df


def _area_km2(gdf: gpd.GeoDataFrame | pl.DataFrame) -> Optional[np.ndarray]:
    """Per-row area in km2, from `area_m2` if present, else from the H3 cell id."""
    if "area_m2" in gdf.columns:
        return gdf["area_m2"].to_numpy(dtype=float) / 1e6
    if "h3_cell" in gdf.columns:
        return np.array([_cell_area_m2(c) for c in gdf["h3_cell"]], dtype=float) / 1e6
    return None


def _add_pop_jobs_columns(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Add `pop_jobs_total` / `pop_jobs_density` when there is a jobs column; recomputed after every resample."""
    jobs_col = jobs_column(gdf)
    pop_col = _population_column(gdf)
    if jobs_col is None or pop_col is None:
        return gdf
    population = gdf[pop_col].to_numpy(dtype=float)
    jobs = gdf[jobs_col].to_numpy(dtype=float)
    # a cell with only one of the two keeps it
    total = np.nansum(np.vstack([population, jobs]), axis=0)
    total[np.isnan(population) & np.isnan(jobs)] = np.nan
    gdf[POP_JOBS_TOTAL_COLUMN] = total
    # global-schema names too, when the local name differs
    if jobs_col != GLOBAL_WORKPLACES_COLUMN and GLOBAL_WORKPLACES_COLUMN not in gdf.columns:
        gdf[GLOBAL_WORKPLACES_COLUMN] = gdf[jobs_col].to_numpy(dtype=float)
    if GLOBAL_POP_AND_WORKPLACES_COLUMN not in gdf.columns:
        gdf[GLOBAL_POP_AND_WORKPLACES_COLUMN] = total

    area_km2 = _area_km2(gdf)
    if area_km2 is not None:
        gdf[POP_JOBS_DENSITY_COLUMN] = total / np.where(area_km2 > 0, area_km2, np.nan)
    return gdf


def _finalize_population_columns(gdf: gpd.GeoDataFrame | pl.DataFrame, uses_census: bool, worldpop_only_population: bool = False) -> gpd.GeoDataFrame | pl.DataFrame:
    """Set `census_residents` / `worldpop_residents` and overwrite `population` and `pop_density`.

    Call last: it replaces the source columns the other derived columns read. `population` is residents only:
    census, or WorldPop without a census or with `worldpop_only_population`.

    Args:
        gdf: Grid (pandas or polars).
        uses_census: The area has a census source.
        worldpop_only_population: Take WorldPop even with a census.

    Returns:
        The table, same type.
    """
    worldpop_col = _worldpop_population_column(gdf)
    if worldpop_col is not None:
        gdf[WORLDPOP_RESIDENTS_COLUMN] = gdf[worldpop_col].astype(float)

    census_col = _census_population_column(gdf) if uses_census else None
    if census_col is not None:
        gdf[CENSUS_RESIDENTS_COLUMN] = gdf[census_col].astype(float)
        if census_col != "population":
            gdf = gdf.drop(columns=[census_col])

    # `population` is residents only; residents + workplaces is `pop_jobs_total`
    if CENSUS_RESIDENTS_COLUMN in gdf.columns and not worldpop_only_population:
        new_population = gdf[CENSUS_RESIDENTS_COLUMN].to_numpy(dtype=float)
    elif WORLDPOP_RESIDENTS_COLUMN in gdf.columns:
        new_population = gdf[WORLDPOP_RESIDENTS_COLUMN].to_numpy(dtype=float)
    else:
        new_population = None

    if new_population is not None:
        gdf["population"] = new_population
        if "area_m2" in gdf.columns:
            area_km2 = gdf["area_m2"].to_numpy(dtype=float) / 1e6
            gdf["pop_density"] = gdf["population"].to_numpy(dtype=float) / np.where(area_km2 > 0, area_km2, np.nan)

    drop_leftover = [
        c for c in ("population_worldpop", "worldpop_population_map_source", "worldpop_population")
        if c in gdf.columns
    ]
    if drop_leftover:
        gdf = gdf.drop(columns=drop_leftover)
    return gdf


def _finalize_population_columns_polars(df: pl.DataFrame, uses_census: bool, worldpop_only_population: bool = False) -> pl.DataFrame:
    """Polars mirror of `_finalize_population_columns` -- see that function's docstring."""
    worldpop_col = _worldpop_population_column(df)
    if worldpop_col is not None:
        df = df.with_columns(pl.col(worldpop_col).cast(pl.Float64).alias(WORLDPOP_RESIDENTS_COLUMN))

    census_col = _census_population_column(df) if uses_census else None
    if census_col is not None:
        df = df.with_columns(pl.col(census_col).cast(pl.Float64).alias(CENSUS_RESIDENTS_COLUMN))
        if census_col != "population":
            df = df.drop(census_col)

    new_population_expr = None
    if CENSUS_RESIDENTS_COLUMN in df.columns and not worldpop_only_population:
        new_population_expr = pl.col(CENSUS_RESIDENTS_COLUMN).cast(pl.Float64)   # residents only
    elif WORLDPOP_RESIDENTS_COLUMN in df.columns:
        new_population_expr = pl.col(WORLDPOP_RESIDENTS_COLUMN).cast(pl.Float64)

    if new_population_expr is not None:
        df = df.with_columns(new_population_expr.alias("population"))
        if "area_m2" in df.columns:
            safe_area = pl.Series(
                "__safe_area_km2", np.where(df["area_m2"].cast(pl.Float64).to_numpy() / 1e6 > 0, df["area_m2"].cast(pl.Float64).to_numpy() / 1e6, np.nan)
            )
            df = df.with_columns((pl.col("population").cast(pl.Float64) / safe_area).alias("pop_density"))

    drop_leftover = [
        c for c in ("population_worldpop", "worldpop_population_map_source", "worldpop_population")
        if c in df.columns
    ]
    if drop_leftover:
        df = df.drop(drop_leftover)
    return df


# Derived density and share columns, recomputed after every resample from the absolute columns (people or jobs per km2):
# census and WorldPop `population_density`, `jobs_density`, `jobs_and_population_density`, `jobs_share` = jobs / (people + jobs).
# Each is skipped when its inputs are missing.


def _add_derived_density_columns(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Add `population_density`/`worldpop_population_density`/`jobs_density`/`jobs_and_population_density`/`jobs_share` where their real inputs exist."""
    area_km2 = _area_km2(gdf)
    if area_km2 is None:
        return gdf
    safe_area = np.where(area_km2 > 0, area_km2, np.nan)

    census_pop_col = _census_population_column(gdf)
    if census_pop_col is not None:
        gdf["population_density"] = gdf[census_pop_col].to_numpy(dtype=float) / safe_area

    worldpop_col = _worldpop_population_column(gdf)
    if worldpop_col is not None:
        gdf["worldpop_population_density"] = gdf[worldpop_col].to_numpy(dtype=float) / safe_area
        # without census, duplicate the WorldPop density as `population_density`
        if census_pop_col is None:
            gdf["population_density"] = gdf["worldpop_population_density"]

    # residents within 500 m / 1 / 2 / 3 km of the cell centre over those cells' area; H3 grids only
    _pc = census_pop_col or worldpop_col
    if _pc is not None and "h3_cell" in gdf.columns and len(gdf):
        from transitlos.access.neighbourhood import DENSITY_RADII, density_within_multi

        _dv = density_within_multi(gdf["h3_cell"].astype(str).to_numpy(), gdf[_pc].to_numpy(dtype=float), [r for _, r in DENSITY_RADII])
        from transitlos.access.neighbourhood import buffer_column
        for (_dc, _r), _v in zip(DENSITY_RADII, _dv):
            gdf[buffer_column("population", _r)] = _v       # population_per_km2_buffer_3km
        # the same buffers per supranational source, named after it
        for _prefix, _base, _col in (("worldpop_", "worldpop_population", worldpop_col), ("gba_", "gba_population", GBA_POPULATION_COLUMN if GBA_POPULATION_COLUMN in gdf.columns else None)):
            if _col is not None and _col in gdf.columns:
                _dv2 = density_within_multi(gdf["h3_cell"].astype(str).to_numpy(), gdf[_col].to_numpy(dtype=float), [r for _, r in DENSITY_RADII])
                for (_dc, _r), _v in zip(DENSITY_RADII, _dv2):
                    gdf[buffer_column(_base, _r)] = _v

    jobs_col = jobs_column(gdf)
    if jobs_col is not None:
        jobs = gdf[jobs_col].to_numpy(dtype=float)
        gdf["jobs_density"] = jobs / safe_area
        pop_col = _population_column(gdf)
        if pop_col is not None:
            population = gdf[pop_col].to_numpy(dtype=float)
            denom = population + jobs
            gdf["jobs_share"] = np.where(denom > 0, jobs / denom, np.nan)

    if POP_JOBS_DENSITY_COLUMN in gdf.columns:
        gdf["jobs_and_population_density"] = gdf[POP_JOBS_DENSITY_COLUMN]

    return gdf


def _add_derived_density_columns_polars(df: pl.DataFrame) -> pl.DataFrame:
    """Polars mirror of `_add_derived_density_columns`."""
    if "area_m2" in df.columns:
        area_km2 = df["area_m2"].cast(pl.Float64).to_numpy() / 1e6
    elif "h3_cell" in df.columns:
        area_km2 = _cell_area_m2_series(df["h3_cell"]) / 1e6
    else:
        return df
    safe_area = pl.Series("__safe_area_km2", np.where(area_km2 > 0, area_km2, np.nan))

    exprs = []
    census_pop_col = _census_population_column(df)
    if census_pop_col is not None:
        exprs.append((pl.col(census_pop_col).cast(pl.Float64) / safe_area).alias("population_density"))

    worldpop_col = _worldpop_population_column(df)
    if worldpop_col is not None:
        exprs.append((pl.col(worldpop_col).cast(pl.Float64) / safe_area).alias("worldpop_population_density"))
        # as in `_add_derived_density_columns`
        if census_pop_col is None:
            exprs.append(pl.col(worldpop_col).cast(pl.Float64).truediv(safe_area).alias("population_density"))

    jobs_col = jobs_column(df)
    pop_col = _population_column(df)
    if jobs_col is not None:
        exprs.append((pl.col(jobs_col).cast(pl.Float64) / safe_area).alias("jobs_density"))
        if pop_col is not None:
            denom = pl.col(pop_col).cast(pl.Float64) + pl.col(jobs_col).cast(pl.Float64)
            exprs.append(
                pl.when(denom > 0)
                .then(pl.col(jobs_col).cast(pl.Float64) / denom)
                .otherwise(None)
                .alias("jobs_share")
            )
    if exprs:
        df = df.with_columns(exprs)
    if POP_JOBS_DENSITY_COLUMN in df.columns:
        df = df.with_columns(pl.col(POP_JOBS_DENSITY_COLUMN).alias("jobs_and_population_density"))
    _pc = census_pop_col or worldpop_col
    if _pc is not None and "h3_cell" in df.columns and df.height:   # neighbourhood densities, as in the pandas version
        from transitlos.access.neighbourhood import DENSITY_RADII, density_within_multi

        _dv = density_within_multi(df["h3_cell"].cast(pl.Utf8).to_numpy(), df[_pc].cast(pl.Float64).fill_null(0.0).to_numpy(), [r for _, r in DENSITY_RADII])
        from transitlos.access.neighbourhood import buffer_column
        df = df.with_columns([pl.Series(buffer_column("population", _r), _v) for (_, _r), _v in zip(DENSITY_RADII, _dv)])
        for _prefix, _base, _col in (("worldpop_", "worldpop_population", worldpop_col), ("gba_", "gba_population", GBA_POPULATION_COLUMN if GBA_POPULATION_COLUMN in df.columns else None)):
            if _col is not None and _col in df.columns:
                _dv2 = density_within_multi(df["h3_cell"].cast(pl.Utf8).to_numpy(), df[_col].cast(pl.Float64).fill_null(0.0).to_numpy(), [r for _, r in DENSITY_RADII])
                df = df.with_columns([pl.Series(buffer_column(_base, _r), _v) for (_, _r), _v in zip(DENSITY_RADII, _dv2)])
    return df


def filter_populated(gdf: gpd.GeoDataFrame, positive_only: bool = False) -> gpd.GeoDataFrame:
    """Keep rows with more than 1 person or job, whatever their `level_of_service`."""
    cols = _occupancy_columns(gdf)
    if not cols:
        return gdf
    keep = np.zeros(len(gdf), dtype=bool)
    for col in cols:
        values = pd.to_numeric(gdf[col], errors="coerce").to_numpy(dtype=float)
        # h3 levels (`positive_only`) keep any occupancy (the density rule ran at native resolution); polygons need `OCCUPANCY_MIN`
        keep |= np.isfinite(values) & ((values > 0) if positive_only else (values >= OCCUPANCY_MIN))
    out = gdf[keep].copy()
    _rescale_uninhabited(gdf, out, cols)
    return out


def _rescale_uninhabited(before: gpd.GeoDataFrame, after: gpd.GeoDataFrame, cols: list) -> None:
    """Scale the kept rows so the counts of the dropped rows are not lost. In place."""
    from ..h3_population import log_roadless

    for col in cols:
        total = float(np.nansum(pd.to_numeric(before[col], errors="coerce").to_numpy(dtype=float)))
        kept = float(np.nansum(pd.to_numeric(after[col], errors="coerce").to_numpy(dtype=float)))
        if total > 0 and kept > 0 and total - kept > 1e-9 * total:
            log_roadless(f"{len(before) - len(after):,} uninhabited rows", col, total, total - kept, 0.0, 0.0, 0.0, rescaled_to=total,
                         how="in rows with fewer than 1 resident and 1 job of any source")
            after[col] = pd.to_numeric(after[col], errors="coerce") * (total / kept)


#: minimum people or jobs, from any source, for a cell or polygon to be drawn
OCCUPANCY_MIN = 1.0


def _occupancy_columns(gdf: gpd.GeoDataFrame | pl.DataFrame) -> list:
    """Every population and jobs column of `gdf`, one per source."""
    cols = [c for c in (_population_column(gdf), WORLDPOP_RESIDENTS_COLUMN, CENSUS_RESIDENTS_COLUMN, GBA_POPULATION_COLUMN, jobs_column(gdf)) if c and c in gdf.columns]
    return list(dict.fromkeys(cols))


def _cell_area_m2_series(cells: pl.Series) -> np.ndarray:
    """Cell area (m2) from `h3.cell_area`; h3ronpy differs in the 8th digit, which can flip the median-based `equity_flag`."""
    return np.fromiter((_cell_area_m2(c) for c in cells), dtype=float, count=len(cells))


def _add_pop_jobs_columns_polars(df: pl.DataFrame) -> pl.DataFrame:
    """Polars mirror of `_add_pop_jobs_columns` (no-op without a jobs column)."""
    jobs_col, pop_col = jobs_column(df), _population_column(df)
    if jobs_col is None or pop_col is None:
        return df
    # a cell with only one of the two gets that one
    total = (
        pl.when(_nan_or_null(pop_col) & _nan_or_null(jobs_col))
        .then(None)
        .otherwise(
            pl.when(_nan_or_null(pop_col)).then(0.0).otherwise(pl.col(pop_col))
            + pl.when(_nan_or_null(jobs_col)).then(0.0).otherwise(pl.col(jobs_col))
        )
    )
    df = df.with_columns(total.cast(pl.Float64).alias(POP_JOBS_TOTAL_COLUMN))
    if jobs_col != GLOBAL_WORKPLACES_COLUMN and GLOBAL_WORKPLACES_COLUMN not in df.columns:
        df = df.with_columns(pl.col(jobs_col).cast(pl.Float64).alias(GLOBAL_WORKPLACES_COLUMN))
    if GLOBAL_POP_AND_WORKPLACES_COLUMN not in df.columns:
        df = df.with_columns(pl.col(POP_JOBS_TOTAL_COLUMN).alias(GLOBAL_POP_AND_WORKPLACES_COLUMN))

    if "area_m2" in df.columns:
        area_km2 = df["area_m2"].cast(pl.Float64).to_numpy() / 1e6
    elif "h3_cell" in df.columns:
        area_km2 = _cell_area_m2_series(df["h3_cell"]) / 1e6
    else:
        return df
    area_km2 = np.where(area_km2 > 0, area_km2, np.nan)
    return df.with_columns(
        (pl.col(POP_JOBS_TOTAL_COLUMN) / pl.Series(POP_JOBS_DENSITY_COLUMN, area_km2)).alias(
            POP_JOBS_DENSITY_COLUMN
        )
    )


def _filter_populated_polars(df: pl.DataFrame) -> pl.DataFrame:
    """Polars mirror of `filter_populated(positive_only=True)` (h3 levels only: any population / jobs source > 0, never access-based)."""
    cols = _occupancy_columns(df)
    if not cols:
        return df
    cond = None
    for col in cols:
        c = pl.col(col).cast(pl.Float64)
        c = c.is_finite() & (c > 0)
        cond = c if cond is None else (cond | c.fill_null(False))
    out = df.filter(cond.fill_null(False))
    from ..h3_population import log_roadless

    for col in cols:
        total = float(df[col].cast(pl.Float64).fill_nan(None).sum() or 0.0)
        kept = float(out[col].cast(pl.Float64).fill_nan(None).sum() or 0.0)
        if total > 0 and kept > 0 and total - kept > 1e-9 * total:
            log_roadless(f"{df.height - out.height:,} uninhabited rows", col, total, total - kept, 0.0, 0.0, 0.0, rescaled_to=total,
                         how="in rows with fewer than 1 resident and 1 job of any source")
            out = out.with_columns(pl.col(col).cast(pl.Float64) * (total / kept))
    return out


def _native_density_rule(h3_grid: gpd.GeoDataFrame | pl.DataFrame, min_per_km2: float) -> gpd.GeoDataFrame | pl.DataFrame:
    """Keep a native cell when residents (any source) plus jobs reach `min_per_km2`.

    Dropped counts go to the kept cells with one factor per group (WorldPop, census, jobs, GBA); WorldPop and GBA
    are scaled to the census total. Polars or pandas in, same type out (`transitlos.access.grid_rules`).
    """
    import h3ronpy

    from ..h3_population import log_roadless

    is_pl = isinstance(h3_grid, pl.DataFrame)
    n = h3_grid.height if is_pl else len(h3_grid)
    if not n or "h3_cell" not in h3_grid.columns:
        return h3_grid

    def arr(c: str) -> np.ndarray:
        """Column as a float array."""
        v = h3_grid[c].cast(pl.Float64).to_numpy() if is_pl else pd.to_numeric(h3_grid[c], errors="coerce").to_numpy(dtype=float)
        return np.nan_to_num(np.asarray(v, dtype=float))

    cells = h3_grid["h3_cell"].to_list() if is_pl else h3_grid["h3_cell"].astype(str).tolist()
    area = np.asarray(h3ronpy.cells_area_km2(np.asarray(h3ronpy.cells_parse(cells)).astype(np.uint64))).astype(float)
    wp, cen = _worldpop_population_column(h3_grid), _census_population_column(h3_grid)
    gba = GBA_POPULATION_COLUMN if GBA_POPULATION_COLUMN in h3_grid.columns else None
    jobs = jobs_column(h3_grid)
    j = arr(jobs) if jobs else np.zeros(n)
    dens = j / area
    for src in (wp, cen, gba):
        if src:
            dens = np.maximum(dens, (arr(src) + j) / area)
    keep = dens >= min_per_km2
    census = [c for c in _census_columns(h3_grid) if not _is_rate_col(c) and not _is_building_stock_col(c)]
    jobs_cols = [c for c in census if c in JOBS_COLUMN_CANDIDATES or c.startswith("lodes_wac_") or "jobs" in c.lower()]
    groups = [("WorldPop", wp, [c for c in [wp, *[c for c in h3_grid.columns if isinstance(c, str) and c.startswith("worldpop_") and not _is_rate_col(c)]] if c]),
              ("census residents", cen, [c for c in census if c not in jobs_cols]),
              ("jobs", jobs, jobs_cols if jobs in jobs_cols else ([jobs] if jobs else [])),
              ("GBA", gba, [gba] if gba else [])]
    out = h3_grid.filter(pl.Series(keep)) if is_pl else h3_grid[keep].copy()
    census_total = float(arr(cen).sum()) if cen else 0.0   # census total of the area
    for name, anchor, cols in groups:
        cols = [c for c in dict.fromkeys(cols) if c in h3_grid.columns]
        if not anchor or anchor not in cols:
            continue
        total = float(arr(anchor).sum()); kept = float(arr(anchor)[keep].sum())
        if name in ("WorldPop", "GBA") and census_total > 0:
            total = census_total
        if total <= 0 or kept <= 0 or abs(total - kept) <= 1e-9 * total:
            continue
        log_roadless(f"{n - int(keep.sum()):,} native cells below {min_per_km2:g} residents + jobs per km2", f"{name} ({anchor})", total, total - kept,
                     0.0, 0.0, 0.0, rescaled_to=total, how=f"factor {total / kept:.4f} on {len(cols)} columns"
                     + (" (to the census total population)" if name in ("WorldPop", "GBA") and census_total > 0 else ""),
                     columns=cols, step="active cells (density rule)")
        f = total / kept
        if is_pl:
            out = out.with_columns([(pl.col(c).cast(pl.Float64) * f).alias(c) for c in cols])
        else:
            for c in cols:
                out[c] = pd.to_numeric(out[c], errors="coerce") * f
    return out


def _cell_area_m2(cell: str) -> float:
    """Area of one cell (m2)."""
    return h3.cell_area(cell, unit="m^2")


def _prune_cells_without_people(h3_grid: gpd.GeoDataFrame | pl.DataFrame, config: CityConfig) -> gpd.GeoDataFrame | pl.DataFrame:
    """Drop H3 cells without people or jobs.

    With footprints (`_FLOOR_AREA`) the census people of the buildings count; without, the source census unit or
    raster pixel under the cell needs one person. `keep_cells_without_people` switches it off.
    """
    internal = [c for c in ("_source_population",) if c in h3_grid.columns]
    if config.keep_cells_without_people:
        return h3_grid.drop(columns=internal)
    buildings = bool(_FLOOR_AREA.get("resolution")) and config.uses_census
    if buildings:
        pc = _census_population_column(h3_grid)
        jobs = [c for c in h3_grid.columns if c in JOBS_COLUMN_CANDIDATES or c.startswith("lodes_wac_jobs")]
        cols = [c for c in ([pc] if pc else []) + jobs if c in h3_grid.columns]
        if not cols:
            return h3_grid.drop(columns=internal)
        has = np.zeros(len(h3_grid), bool)
        for c in cols:
            has |= np.nan_to_num(pd.to_numeric(h3_grid[c], errors="coerce").to_numpy(float)) > 0
        how = "after the buildings' spread"
    else:
        if "_source_population" in h3_grid.columns:
            src = pd.to_numeric(h3_grid["_source_population"], errors="coerce").to_numpy(float)
            how = "no building footprints: the census unit under the cell holds under 1 person"
        elif _POP_RASTER.get("path") and Path(_POP_RASTER["path"]).is_file():
            src = _raster_value_at_cells(_POP_RASTER["path"], h3_grid["h3_cell"].to_numpy())
            how = "no building footprints: the raster pixel under the cell holds under 1 person"
        else:
            return h3_grid.drop(columns=internal)
        has = np.nan_to_num(src) >= 1.0
    print(f"[pipeline:{config.key}] cells holding residents or jobs: {int(has.sum()):,} of {len(h3_grid):,} ({how}; the others dropped)", flush=True)
    return h3_grid[has].drop(columns=internal).reset_index(drop=True)


def _clamp_density_to_children_bounds(
    fine: pl.DataFrame, coarse: pl.DataFrame, count_cols: list[str]
) -> pl.DataFrame:
    """Clamp each coarse cell's counts so its density stays within its children's range.

    Args:
        fine: Child grid with `h3_cell` and `count_cols`.
        coarse: Summed parent grid with the same columns.
        count_cols: Additive columns.

    Returns:
        `coarse`, clamped in place.
    """
    import h3ronpy

    if coarse.is_empty() or not count_cols:
        return coarse

    fine_cells = fine["h3_cell"].to_list()
    coarse_resolution = h3.get_resolution(coarse["h3_cell"][0])
    fine_parent = pl.Series("_parent", [h3.cell_to_parent(c, coarse_resolution) for c in fine_cells])
    fine_area = np.asarray(h3ronpy.cells_area_m2(h3ronpy.cells_parse(fine_cells)))
    # grids hold occupied cells only: a parent's area is the sum of its present children's
    effective_area = (
        pl.DataFrame({"_parent": fine_parent, "_area": fine_area})
        .group_by("_parent")
        .agg(pl.col("_area").sum().alias("_effective_area"))
    )
    coarse_area_map = dict(zip(effective_area["_parent"].to_list(), effective_area["_effective_area"].to_list()))
    full_area = np.asarray(h3ronpy.cells_area_m2(h3ronpy.cells_parse(coarse["h3_cell"].to_list())))
    full_area_map = dict(zip(coarse["h3_cell"].to_list(), full_area))

    for col in count_cols:
        if col not in fine.columns or col not in coarse.columns:
            continue
        fine_density = fine[col].cast(pl.Float64).to_numpy() / fine_area
        # only children with a value count, so the clamp never changes an exact sum
        bounds = (
            pl.DataFrame({"_parent": fine_parent, "_density": fine_density, "_area": fine_area})
            .filter(pl.col("_density").is_finite())
            .group_by("_parent")
            .agg(pl.col("_density").min().alias("_dmin"), pl.col("_density").max().alias("_dmax"), pl.col("_area").sum().alias("_varea"))
        )
        joined = coarse.select(["h3_cell", col]).join(bounds, left_on="h3_cell", right_on="_parent", how="left")
        cells = joined["h3_cell"].to_list()
        varea = joined["_varea"].cast(pl.Float64).to_numpy()
        c_area = np.array([coarse_area_map.get(c, full_area_map[c]) for c in cells], dtype=float)
        c_area = np.where(np.isfinite(varea) & (varea > 0), varea, c_area)
        cur_density = joined[col].cast(pl.Float64).to_numpy() / c_area
        dmin = joined["_dmin"].cast(pl.Float64).to_numpy()
        dmax = joined["_dmax"].cast(pl.Float64).to_numpy()
        has_bounds = np.isfinite(dmin) & np.isfinite(dmax)
        clamped_density = np.where(
            has_bounds, np.clip(cur_density, dmin, dmax), cur_density
        )
        clamped_value = clamped_density * c_area
        coarse = coarse.with_columns(pl.Series(col, clamped_value))
    return coarse
