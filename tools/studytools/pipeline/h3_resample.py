"""Resampling of the H3 grids between resolutions and onto census polygons."""
from __future__ import annotations

from typing import Any

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
import polars as pl
from geohierarchy import GeoHierarchy
from geohierarchy.aggregation import Sum
from UrbanAccessAnalyzer import h3_ops

from .base import (
    _RATE_COLUMNS,
    _census_population_column,
    _is_rate_col,
)
from .column_names import (
    _vote_weight_column,
    _worldpop_population_column,
)
from .population import (
    _clamp_density_to_children_bounds,
)
from .shares import (
    SHARE_COLUMNS,
)


def _sjoin_nearest_chunked(
    left: gpd.GeoDataFrame,
    right: gpd.GeoDataFrame,
    id_col: str,
    chunk_size: int = 2_000,
    pad_m: float = 5_000.0,
) -> gpd.GeoDataFrame:
    """`gpd.sjoin_nearest(left, right)` in chunks of `left`, each searching only `right` points near its bounding box.

    Both inputs must share a projected CRS; `pad_m` is in its units (m).
    """
    if len(left) <= chunk_size:
        return gpd.sjoin_nearest(left, right, how="left")

    right_xy = np.column_stack([right.geometry.x.to_numpy(), right.geometry.y.to_numpy()])
    parts = []
    for start in range(0, len(left), chunk_size):
        chunk = left.iloc[start : start + chunk_size]
        minx, miny, maxx, maxy = chunk.total_bounds
        mask = (
            (right_xy[:, 0] >= minx - pad_m)
            & (right_xy[:, 0] <= maxx + pad_m)
            & (right_xy[:, 1] >= miny - pad_m)
            & (right_xy[:, 1] <= maxy + pad_m)
        )
        local_right = right.loc[mask]
        if local_right.empty:
            # Nothing within the pad: search all.
            local_right = right
        parts.append(gpd.sjoin_nearest(chunk, local_right, how="left"))
    return pd.concat(parts, ignore_index=False)


_RESAMPLE_MAX_CELLS = 3_000_000
_RESAMPLE_SKIP = {
    "GEOID", "_geo_idx", "geometry", "area_m2", "level_of_service", "h3_cell", "equity_flag",
    # reconciled per polygon later, which needs the census value
    "population", "census_residents", "worldpop_residents", "population_overestimation_vs_census", "population_underestimation_vs_census",
}


def _resample_h3_density_1km(
    census_gdf: gpd.GeoDataFrame, h3_grid: gpd.GeoDataFrame, populated_mask: Any,
) -> gpd.GeoDataFrame:
    """Add the neighbourhood density columns to census polygons as the residents-weighted mean of their cells."""
    from transitlos.access.neighbourhood import DENSITY_COLUMNS

    cols = [c for c in DENSITY_COLUMNS if c in h3_grid.columns and c not in census_gdf.columns]
    if not cols:
        return census_gdf
    pc = _census_population_column(h3_grid) or _worldpop_population_column(h3_grid)
    if pc is None:
        return census_gdf
    cells = h3_grid.loc[populated_mask, cols + [pc, "geometry"]].copy()
    if len(cells) > _RESAMPLE_MAX_CELLS or not len(cells):
        return census_gdf
    w = pd.to_numeric(cells[pc], errors="coerce").fillna(0.0)
    data = {f"_dw{i}": pd.to_numeric(cells[c], errors="coerce").fillna(0.0) * w for i, c in enumerate(cols)}
    data["_d1p"] = w
    cells = gpd.GeoDataFrame(data, geometry=cells.geometry.to_numpy(), crs=h3_grid.crs).to_crs(census_gdf.crs)
    hierarchy = GeoHierarchy(crs=census_gdf.crs)
    hierarchy.add_level("_census_map_level", census_gdf[["_geo_idx", "geometry"]].copy(), id_col="_geo_idx")
    sums = list(data)
    hierarchy.add_vector_data(cells, level="_census_map_level", columns=sums,
                              agg={k: Sum(geoweighted=True) for k in sums}, fill_null=None, intersection_mode="exact")
    id_col = hierarchy.id_cols["_census_map_level"]
    r = hierarchy["_census_map_level"][[id_col] + sums].rename(columns={id_col: "_geo_idx"})
    for i, c in enumerate(cols):
        r[c] = np.where(r["_d1p"] > 0, r[f"_dw{i}"] / r["_d1p"].where(r["_d1p"] > 0), np.nan)
    print(f"[pipeline] {', '.join(cols)} on {int(r[cols[0]].notna().sum()):,} census polygons (residents-weighted mean of their cells)")
    return census_gdf.merge(r[["_geo_idx"] + cols], on="_geo_idx", how="left")


def _resample_h3_vote_shares(
    census_gdf: gpd.GeoDataFrame, h3_grid: gpd.GeoDataFrame, populated_mask: Any,
) -> gpd.GeoDataFrame:
    """Add election shares missing on census polygons as the votes-weighted mean of their cells."""
    pairs = {c: _vote_weight_column(c, h3_grid.columns) for c in h3_grid.columns
             if c not in census_gdf.columns and c in _RATE_COLUMNS and pd.api.types.is_numeric_dtype(h3_grid[c])}
    pairs = {c: w for c, w in pairs.items() if w and h3_grid[c].notna().any()}
    if not pairs:
        return census_gdf
    cols = list(pairs)
    cells = h3_grid.loc[populated_mask, [*cols, *set(pairs.values()), "geometry"]]
    if len(cells) > _RESAMPLE_MAX_CELLS or not len(cells):
        return census_gdf
    data = {}
    for i, c in enumerate(cols):
        w = pd.to_numeric(cells[pairs[c]], errors="coerce").fillna(0.0)
        v = pd.to_numeric(cells[c], errors="coerce")
        data[f"_vw{i}"] = (v.fillna(0.0) * w).where(v.notna(), 0.0)
        data[f"_vd{i}"] = w.where(v.notna(), 0.0)
    cells = gpd.GeoDataFrame(data, geometry=cells.geometry.to_numpy(), crs=h3_grid.crs).to_crs(census_gdf.crs)
    hierarchy = GeoHierarchy(crs=census_gdf.crs)
    hierarchy.add_level("_census_map_level", census_gdf[["_geo_idx", "geometry"]].copy(), id_col="_geo_idx")
    sums = list(data)
    hierarchy.add_vector_data(cells, level="_census_map_level", columns=sums, agg={k: Sum(geoweighted=True) for k in sums}, fill_null=None,
                              intersection_mode="exact")
    id_col = hierarchy.id_cols["_census_map_level"]
    r = hierarchy["_census_map_level"][[id_col] + sums].rename(columns={id_col: "_geo_idx"})
    for i, c in enumerate(cols):
        r[c] = np.where(r[f"_vd{i}"] > 0, r[f"_vw{i}"] / r[f"_vd{i}"].where(r[f"_vd{i}"] > 0), np.nan)
    print(f"[pipeline] election shares on census polygons (votes-weighted mean of their cells): {cols}")
    return census_gdf.merge(r[["_geo_idx"] + cols], on="_geo_idx", how="left")


def _resample_missing_h3_counts(
    census_gdf: gpd.GeoDataFrame, h3_grid: gpd.GeoDataFrame, populated_mask: Any
) -> gpd.GeoDataFrame:
    """Area-weighted sum of the H3 count columns that the census polygons lack or leave blank; native values are never overwritten.

    Skipped above `_RESAMPLE_MAX_CELLS` populated cells.
    """
    from transitlos.map.build import absolute_fields

    census_gdf = _resample_h3_density_1km(census_gdf, h3_grid, populated_mask)
    census_gdf = _resample_h3_vote_shares(census_gdf, h3_grid, populated_mask)
    # Columns blank on this level (unpublished) are filled from the cells.
    blank = [c for c in census_gdf.columns if c in h3_grid.columns and pd.to_numeric(census_gdf[c], errors="coerce").isna().all()]
    missing = [
        c for c in absolute_fields(list(h3_grid.columns))
        if (c not in census_gdf.columns or c in blank) and c not in _RESAMPLE_SKIP
        and pd.api.types.is_numeric_dtype(h3_grid[c]) and h3_grid[c].notna().any()
    ]
    if not missing:
        return census_gdf
    census_gdf = census_gdf.drop(columns=[c for c in missing if c in census_gdf.columns])
    cells = h3_grid.loc[populated_mask, [*missing, "geometry"]]
    if len(cells) > _RESAMPLE_MAX_CELLS:
        print(f"[pipeline] skipping h3->census resampling of {len(missing)} count columns: {len(cells)} cells > {_RESAMPLE_MAX_CELLS}")
        return census_gdf
    cells = gpd.GeoDataFrame(cells, geometry="geometry", crs=h3_grid.crs).to_crs(census_gdf.crs)
    hierarchy = GeoHierarchy(crs=census_gdf.crs)
    hierarchy.add_level("_census_map_level", census_gdf[["_geo_idx", "geometry"]].copy(), id_col="_geo_idx")
    hierarchy.add_vector_data(
        cells,
        level="_census_map_level",
        columns=missing,
        agg={c: Sum(geoweighted=True) for c in missing},
        fill_null=None,
        intersection_mode="exact",
    )
    id_col = hierarchy.id_cols["_census_map_level"]
    resampled = hierarchy["_census_map_level"][[id_col, *missing]].rename(columns={id_col: "_geo_idx"})
    print(f"[pipeline] resampled {len(missing)} h3 count columns onto census polygons: {missing}")
    return census_gdf.merge(resampled, on="_geo_idx", how="left")


def _resample_h3(h3_grid: Any, target_resolution: int, sum_cols: list[str]) -> pl.DataFrame:
    """Resample an H3 grid (GeoPandas or Polars) to a coarser resolution.

    Counts are summed; level of service and rate columns are population-weighted means (plain mean of LOS where the population is 0).
    Share columns are dropped and recomputed later from the summed counts.
    """
    # counts: sum; rates: population-weighted mean; shares: recomputed later.
    share_cols = [c for c in sum_cols if c in SHARE_COLUMNS]
    rate_cols = [c for c in sum_cols if c not in share_cols and _is_rate_col(c)]
    count_cols = [c for c in sum_cols if c not in share_cols and c not in rate_cols]

    keep_cols = ["h3_cell", "level_of_service", "population"] + count_cols + rate_cols
    df = h3_grid.select(keep_cols) if isinstance(h3_grid, pl.DataFrame) else pl.from_pandas(h3_grid[keep_cols].copy())
    df = df.with_columns(
        (pl.col("level_of_service").fill_null(0.0) * pl.col("population")).alias("_weighted_access"),
        # Plain mean fallback for cells with zero population.
        pl.col("level_of_service").fill_null(0.0).alias("_access_sum"),
        pl.lit(1.0).alias("_access_n"),
    )
    # Own weight per rate: null cells add neither value nor weight.
    for col in rate_cols:
        df = df.with_columns(
            (pl.col(col) * pl.col("population")).alias(f"_weighted_{col}"),
            pl.when(pl.col(col).is_not_null()).then(pl.col("population")).otherwise(0.0).alias(f"_weight_{col}"),
        )
    additive_cols = (
        ["population", "_weighted_access", "_access_sum", "_access_n"]
        + count_cols
        + [f"_weighted_{c}" for c in rate_cols]
        + [f"_weight_{c}" for c in rate_cols]
    )
    resampled = h3_ops.resample(
        df.drop(rate_cols), target_resolution=target_resolution, columns=additive_cols, method="sum"
    )
    resampled = resampled.with_columns(
        pl.when(pl.col("population") > 0)
        .then(pl.col("_weighted_access") / pl.col("population"))
        .when(pl.col("_access_n") > 0)
        .then(pl.col("_access_sum") / pl.col("_access_n"))
        .otherwise(0.0)
        .alias("level_of_service")
    ).drop("_weighted_access", "_access_sum", "_access_n")
    for col in rate_cols:
        resampled = resampled.with_columns(
            pl.when(pl.col(f"_weight_{col}") > 0)
            .then(pl.col(f"_weighted_{col}") / pl.col(f"_weight_{col}"))
            .otherwise(None)
            .alias(col)
        ).drop(f"_weighted_{col}", f"_weight_{col}")
    resampled = _clamp_density_to_children_bounds(df, resampled, ["population"] + count_cols)
    return resampled


def _resample_h3_chunked(
    h3_grid: Any, target_resolution: int, sum_cols: list[str], chunk_h3_resolution: int
) -> pl.DataFrame:
    """`_resample_h3` per H3 parent cell of `chunk_h3_resolution`; exact because H3 cells nest.

    `chunk_h3_resolution` must be <= `target_resolution` (ValueError otherwise).
    """
    if chunk_h3_resolution > target_resolution:
        raise ValueError(
            f"_resample_h3_chunked: chunk_h3_resolution ({chunk_h3_resolution}) must be "
            f"<= target_resolution ({target_resolution}) -- a target cell must nest "
            "inside exactly one chunk cell, or resampling would need cross-chunk merging."
        )
    cells = h3_grid["h3_cell"].to_list()
    parents = pl.Series("_chunk_parent", [h3.cell_to_parent(c, chunk_h3_resolution) for c in cells])
    tagged = h3_grid.with_columns(parents) if isinstance(h3_grid, pl.DataFrame) else pl.from_pandas(h3_grid).with_columns(parents)

    chunks = []
    for parent in tagged["_chunk_parent"].unique().to_list():
        sub = tagged.filter(pl.col("_chunk_parent") == parent).drop("_chunk_parent")
        resampled = _resample_h3(sub, target_resolution=target_resolution, sum_cols=sum_cols)
        if resampled.height:
            chunks.append(resampled)
    if not chunks:
        return _resample_h3(h3_grid.head(0) if isinstance(h3_grid, pl.DataFrame) else pl.from_pandas(h3_grid.head(0)), target_resolution, sum_cols)
    return pl.concat(chunks, how="vertical")
