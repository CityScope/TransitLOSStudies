"""WorldPop columns: scaling to the census, gap filling and demographic layers."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional
import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl

from .base import (
    _census_population_column,
)
from .column_names import (
    _worldpop_population_column,
)


def _clip_worldpop_parts(frames: list) -> None:
    """Clip WorldPop parts (urban, sex, age) to the cell's WorldPop residents (rasters are summed separately)."""
    import numpy as np

    for k, df in list(frames.items()):
        if df is None or "worldpop_residents" not in df.columns:
            continue
        wp = df["worldpop_residents"].to_numpy(dtype=float)
        shares = {"worldpop_urbanPopulation": "worldpop_urban_share", "worldpop_malePopulation": "worldpop_male_share", "worldpop_femalePopulation": "worldpop_female_share",
                  "worldpop_under18Population": "worldpop_children_share", "worldpop_over65Population": "worldpop_elderly_share", "worldpop_adultPopulation": "worldpop_adult_share"}
        for col, sh in shares.items():
            if col in df.columns:
                v = df[col].to_numpy(dtype=float)
                bad = np.isfinite(v) & np.isfinite(wp) & (v > wp)
                if bad.any():
                    df = df.copy() if df is frames[k] else df
                    df.loc[bad, col] = wp[bad]
                    if sh in df.columns:
                        df[sh] = np.where(wp > 0, df[col].to_numpy(dtype=float) / np.where(wp > 0, wp, 1.0), 0.0)
        frames[k] = df


#: the four WorldPop-vs-census columns, in the order they are written
WORLDPOP_VS_CENSUS = ("population_overestimation_vs_census", "population_underestimation_vs_census", "worldpop_overestimation_share", "worldpop_underestimation_share")


def _with_worldpop(df: pd.DataFrame, worldpop: np.ndarray) -> pd.DataFrame:
    """`df` with these WorldPop residents and the columns that follow: differences with the census and, on H3 tables, densities."""
    from transitlos.access.neighbourhood import DENSITY_RADII, buffer_column, density_within_multi

    out = df.copy()
    wp = np.asarray(worldpop, dtype=float)
    w = np.nan_to_num(wp)
    census = np.nan_to_num(out["census_residents"].to_numpy(dtype=float))
    out["worldpop_residents"] = wp
    over, under = np.maximum(0.0, w - census), np.maximum(0.0, census - w)
    out[WORLDPOP_VS_CENSUS[0]], out[WORLDPOP_VS_CENSUS[1]] = over, under
    out[WORLDPOP_VS_CENSUS[2]] = np.where(w > 0, over / np.where(w > 0, w, 1.0), 0.0)
    out[WORLDPOP_VS_CENSUS[3]] = np.where(census > 0, under / np.where(census > 0, census, 1.0), 0.0)
    if "h3_cell" in out.columns:
        import h3

        cells = out["h3_cell"].astype(str).tolist()
        if "worldpop_population" in out.columns:
            out["worldpop_population"] = wp
        if "worldpop_population_density" in out.columns:
            out["worldpop_population_density"] = wp / np.array([h3.cell_area(c, unit="km^2") for c in cells])
        radii = [(r, buffer_column("worldpop_population", r)) for _, r in DENSITY_RADII]
        radii = [(r, c) for r, c in radii if c in out.columns]
        if radii:
            for (_, c), v in zip(radii, density_within_multi(cells, w, [r for r, _ in radii])):
                out[c] = v
    return out


def _census_and_worldpop(city_dir: Path, h3_by_resolution: dict) -> Optional[pd.DataFrame]:
    """Census and WorldPop residents per finest cell, WorldPop scaled to the census total by one factor; None without census.

    Read from the complete `results/metro/h3_grid.parquet` (map tables leave cells out), else the finest table with both.
    """
    import pandas as pd
    import pyarrow.parquet as pq

    cols = ["h3_cell", "census_residents", "worldpop_residents"]
    f = Path(city_dir) / "results" / "metro" / "h3_grid.parquet"
    if f.is_file() and set(cols) <= set(pq.read_schema(f).names):
        src = pd.read_parquet(f, columns=cols)
    else:
        src = next((t[cols] for r, t in sorted(h3_by_resolution.items(), key=lambda kv: -int(kv[0])) if t is not None and set(cols) <= set(t.columns)), None)
    if src is None:
        return None
    src = pd.DataFrame({"h3_cell": src["h3_cell"].astype(str), "census_residents": src["census_residents"].astype(float).fillna(0.0),
                        "worldpop_residents": src["worldpop_residents"].astype(float).fillna(0.0)})
    total = src["worldpop_residents"].sum()
    if not total > 0 or not src["census_residents"].sum() > 0:
        return None
    counted = next((t["census_residents"] for r, t in sorted(h3_by_resolution.items(), key=lambda kv: -int(kv[0])) if t is not None and "census_residents" in t.columns), src["census_residents"])
    factor = float(np.nansum(counted.to_numpy(dtype=float)) / total)
    print(f"[pipeline] WorldPop scaled to the census total with one factor: x{factor:.4f}")
    src["worldpop_residents"] *= factor
    src.attrs["factor"] = factor
    return src


def _compare_worldpop_with_census(city_dir: Path, h3_by_resolution: dict, census_by_level: Optional[dict], stats_grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Give every table census, WorldPop and their over / underestimation (absolute and share), from the same finest cells."""
    import h3
    import pandas as pd

    src = _census_and_worldpop(city_dir, h3_by_resolution)
    if src is None:
        return stats_grid
    cells = src["h3_cell"].tolist()
    src_res = h3.get_resolution(cells[0])
    sums = {}

    def compare(df: gpd.GeoDataFrame | None) -> gpd.GeoDataFrame | None:
        """One table with the census, WorldPop and difference columns."""
        if df is None or "worldpop_residents" not in df.columns or "h3_cell" not in df.columns or not len(df):
            return df
        res = h3.get_resolution(str(df["h3_cell"].iloc[0]))
        if res > src_res:
            return df
        if res not in sums:
            key = cells if res == src_res else [h3.cell_to_parent(c, res) for c in cells]
            sums[res] = src[["census_residents", "worldpop_residents"]].groupby(pd.Index(key)).sum()
        both = sums[res].reindex(df["h3_cell"].astype(str)).fillna(0.0)
        out = df.copy()
        if "census_residents" not in out.columns:
            out["census_residents"] = both["census_residents"].to_numpy()
        return _with_worldpop(out, both["worldpop_residents"].to_numpy())

    for k, df in list(h3_by_resolution.items()):
        h3_by_resolution[k] = compare(df)
    for k, df in list((census_by_level or {}).items()):   # census polygons: their WorldPop sum is raw, the census count is real
        if df is not None and "worldpop_residents" in df.columns and "census_residents" in df.columns:
            census_by_level[k] = _with_worldpop(df, df["worldpop_residents"].to_numpy(dtype=float) * src.attrs["factor"])
    return compare(stats_grid)


def _zero_fill_worldpop_differences(frames: list) -> None:
    """Set the four WorldPop-vs-census columns to 0 where there is no census count."""
    for k, df in list(frames.items()):
        if df is None or "worldpop_residents" not in df.columns:
            continue
        cols = [c for c in ("population_overestimation_vs_census", "population_underestimation_vs_census", "worldpop_overestimation_share", "worldpop_underestimation_share") if c in df.columns]
        if cols:
            out = df.copy()
            out[cols] = out[cols].fillna(0.0)
            frames[k] = out


def _add_worldpop_outside_census_columns(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Add WorldPop over / underestimation against the census, absolute and share; only with both populations.

    Overestimation = max(0, worldpop - census), share of worldpop; underestimation = max(0, census - worldpop),
    share of census (NaN for a zero denominator).
    """
    census_col = _census_population_column(gdf)
    worldpop_col = _worldpop_population_column(gdf)
    if census_col is None or worldpop_col is None:
        return gdf
    census_pop = gdf[census_col].to_numpy(dtype=float)
    worldpop_pop = gdf[worldpop_col].to_numpy(dtype=float)
    overestimation = np.maximum(0.0, worldpop_pop - census_pop)
    underestimation = np.maximum(0.0, census_pop - worldpop_pop)
    gdf["population_overestimation_vs_census"] = overestimation
    gdf["population_underestimation_vs_census"] = underestimation
    gdf["worldpop_overestimation_share"] = overestimation / np.where(worldpop_pop != 0, worldpop_pop, np.nan)
    gdf["worldpop_underestimation_share"] = underestimation / np.where(census_pop != 0, census_pop, np.nan)
    return gdf


def _add_worldpop_outside_census_columns_polars(df: pl.DataFrame) -> pl.DataFrame:
    """Polars mirror of `_add_worldpop_outside_census_columns` -- see that function's docstring."""
    census_col = _census_population_column(df)
    worldpop_col = _worldpop_population_column(df)
    if census_col is None or worldpop_col is None:
        return df
    census_f = pl.col(census_col).cast(pl.Float64)
    worldpop_f = pl.col(worldpop_col).cast(pl.Float64)
    overestimation = (worldpop_f - census_f).clip(lower_bound=0.0)
    underestimation = (census_f - worldpop_f).clip(lower_bound=0.0)
    return df.with_columns(
        overestimation.alias("population_overestimation_vs_census"),
        underestimation.alias("population_underestimation_vs_census"),
    ).with_columns(
        pl.when(worldpop_f != 0)
        .then(pl.col("population_overestimation_vs_census") / worldpop_f)
        .otherwise(None)
        .alias("worldpop_overestimation_share"),
        pl.when(census_f != 0)
        .then(pl.col("population_underestimation_vs_census") / census_f)
        .otherwise(None)
        .alias("worldpop_underestimation_share"),
    )
#: population raster of the run, read by `_prune_cells_without_people` where there is no census unit
_POP_RASTER: dict = {}


def _worldpop_year_from_filename(worldpop_filename: str) -> int:
    """Extract the WorldPop dataset year from a `CityConfig.worldpop_filename` like `chn_pop_2025_CN_100m_R2025A_v1.tif`."""
    import re

    m = re.search(r"_pop_(\d{4})_", worldpop_filename)
    if not m:
        raise ValueError(
            f"Could not extract a 4-digit year from worldpop_filename={worldpop_filename!r} "
            "(expected the '..._pop_<year>_...' pattern used by every CityConfig.worldpop_filename)."
        )
    return int(m.group(1))


def _shared_worldpop_dir() -> str:
    """The shared cache's WorldPop folder: the country-wide rasters are downloaded there once for all the places and studies; each place keeps only its clipped ones."""
    from pycensus.cache import get_worldpop_dir

    return str(get_worldpop_dir())


def _join_worldpop_global_schema(
    h3_table: pl.DataFrame,
    aoi: gpd.GeoDataFrame,
    resolution: int,
    year: int,
    cache_dir: Path,
) -> pl.DataFrame:
    """Join the WorldPop `GLOBAL_SCHEMA_FEATURES` layers (not `population`) onto the grid, for areas without census.

    The columns get the bare global names and a `worldpop_` alias; existing columns are not overwritten. The table is
    geometry-free so that hexagon polygons are not in memory during the join.

    Args:
        h3_table: Table with `h3_cell`.
        aoi: Area of interest.
        resolution: H3 resolution.
        year: WorldPop year.
        cache_dir: Raster folder.

    Returns:
        The table with the new columns.

    Raises:
        ValueError: A layer has no data for the country.
    """
    from pycensus.demography.population.worldwide.worldpop.loader import GLOBAL_SCHEMA_FEATURES, download_worldpop_layer

    # the gc per feature bounds memory
    features = [f for f in GLOBAL_SCHEMA_FEATURES if f != "population"]
    collisions = [f for f in features if f in h3_table.columns]
    if collisions:
        print(
            f"[pipeline] WorldPop global-schema join: {collisions} already present on h3_table -- "
            "skipping those to avoid overwriting existing data"
        )
        features = [f for f in features if f not in collisions]

    cache_dir.mkdir(parents=True, exist_ok=True)

    import gc

    for feature in features:
        print(f"[pipeline] downloading/deriving WorldPop '{feature}' raster (year={year})")
        tif_path = download_worldpop_layer(aoi, year, feature, folder=str(cache_dir), raw_folder=_shared_worldpop_dir())
        # area-weighted, mass-conserving resample (a centroid join would leave cells empty)
        from pycensus.demography.population.worldwide.worldpop.h3 import worldpop_raster_to_h3_fast as worldpop_raster_to_h3
        layer_h3 = worldpop_raster_to_h3(tif_path, resolution=resolution, value_col=feature)
        h3_table = h3_table.join(layer_h3, on="h3_cell", how="left").with_columns(
            pl.col(feature).fill_null(0.0)
        )
        # free the large intermediates before the next raster
        del layer_h3
        gc.collect()

    # also alias `worldpop_<name>`, matching the density columns
    h3_table = h3_table.with_columns([
        pl.col(f).alias(f"worldpop_{f}") for f in features if f in h3_table.columns
    ])

    return h3_table


def _filter_cells_touching_country_border(
    h3_grid: gpd.GeoDataFrame,
    geocode_name: str,
    cache_dir: Path,
) -> gpd.GeoDataFrame:
    """Drop (not clip) the cells that intersect the national border line of `geocode_name`.

    Args:
        h3_grid: Grid.
        geocode_name: Nominatim query of the country.
        cache_dir: Folder of the cached `country_boundary.gpkg`.

    Returns:
        The remaining cells.
    """
    from pygeofeatures.osm import admin_polygon
    from ..city_core import CORE_CACHE_DIR

    cache_path = cache_dir / "country_boundary.gpkg"
    if cache_path.exists():
        boundary_gdf = gpd.read_file(cache_path)
    else:
        boundary_gdf = admin_polygon(geocode_name, CORE_CACHE_DIR)
        cache_dir.mkdir(parents=True, exist_ok=True)
        boundary_gdf.to_file(cache_path, driver="GPKG")

    boundary_line = boundary_gdf.to_crs(h3_grid.crs).union_all().boundary
    touches_border = h3_grid.geometry.intersects(boundary_line)
    n_dropped = int(touches_border.sum())
    print(
        f"[pipeline] border clip ({geocode_name}): dropping {n_dropped} of {len(h3_grid)} "
        "h3 cell(s) that touch the national border"
    )
    return h3_grid[~touches_border].reset_index(drop=True)


def _add_worldpop_gapfill(
    h3_grid: gpd.GeoDataFrame,
    aoi: gpd.GeoDataFrame,
    resolution: int,
    year: int,
    cache_dir: Path,
    population_column: str,
) -> gpd.GeoDataFrame:
    """Fill `worldpop_` age and sex columns on the cells without census population (NaN elsewhere).

    No `worldpop_population`: the bare `population` already covers the whole grid.

    Args:
        h3_grid: Grid.
        aoi: Area of interest.
        resolution: H3 resolution.
        year: WorldPop year.
        cache_dir: Raster folder.
        population_column: Census population column; its nulls are the gaps.

    Returns:
        The grid with the new columns.
    """
    from pycensus.demography.population.worldwide.worldpop.loader import GLOBAL_SCHEMA_FEATURES, download_worldpop_layer

    if population_column not in h3_grid.columns:
        print(
            f"[pipeline] WorldPop gap-fill: {population_column!r} not present on h3_grid at all -- "
            "treating every cell as uncovered"
        )
        missing_mask = np.ones(len(h3_grid), dtype=bool)
    else:
        missing_mask = h3_grid[population_column].isna().to_numpy()

    n_missing = int(missing_mask.sum())
    print(
        f"[pipeline] WorldPop gap-fill: {n_missing}/{len(h3_grid)} h3 cells have no real "
        f"{population_column!r} coverage -- filling those with real WorldPop age/sex layers"
    )
    if n_missing == 0:
        return h3_grid

    cache_dir.mkdir(parents=True, exist_ok=True)
    original_index = h3_grid.index
    h3_grid = h3_grid.reset_index(drop=True)  # `missing_mask` above is positional, computed before this reset

    features = [f for f in GLOBAL_SCHEMA_FEATURES if f != "population"]

    import gc

    for feature in features:
        col = f"worldpop_{feature}"
        if col in h3_grid.columns:
            print(f"[pipeline] WorldPop gap-fill: {col!r} already present on h3_grid -- skipping")
            continue
        print(f"[pipeline] WorldPop gap-fill: downloading/deriving '{feature}' raster (year={year})")
        tif_path = download_worldpop_layer(aoi, year, feature, folder=str(cache_dir), raw_folder=_shared_worldpop_dir())
        # Area-weighted, mass-conserving resample, as in `_join_worldpop_global_schema`.
        from pycensus.demography.population.worldwide.worldpop.h3 import worldpop_raster_to_h3_fast as worldpop_raster_to_h3
        layer_h3 = worldpop_raster_to_h3(tif_path, resolution=resolution, value_col=col)
        layer_series = layer_h3.to_pandas().set_index("h3_cell")[col]
        values = h3_grid["h3_cell"].map(layer_series).to_numpy(dtype=float)
        # free intermediates before the next download
        h3_grid[col] = np.where(missing_mask, values, np.nan)
        del layer_h3, layer_series, values
        gc.collect()

    h3_grid.index = original_index
    return h3_grid


def _add_worldpop_demographic_layers(
    h3_grid: gpd.GeoDataFrame,
    aoi: gpd.GeoDataFrame,
    resolution: int,
    year: int,
    cache_dir: Path,
    restrict_to_population_column: Optional[str] = None,
) -> gpd.GeoDataFrame:
    """Join the WorldPop layers (not `population`) as `worldpop_` columns, beside any census columns.

    Existing values are kept; only nulls are filled.

    Args:
        h3_grid: Grid.
        aoi: Area of interest.
        resolution: H3 resolution.
        year: WorldPop year.
        cache_dir: Raster folder.
        restrict_to_population_column: Fill only where this column is not null; None fills everywhere.

    Returns:
        The grid with the new columns.
    """
    from pycensus.demography.population.worldwide.worldpop.loader import GLOBAL_SCHEMA_FEATURES, download_worldpop_layer

    features = [f for f in GLOBAL_SCHEMA_FEATURES if f != "population"]

    cache_dir.mkdir(parents=True, exist_ok=True)
    original_index = h3_grid.index
    h3_grid = h3_grid.reset_index(drop=True)

    if restrict_to_population_column is None:
        covered_mask = None
    elif restrict_to_population_column not in h3_grid.columns:
        print(
            f"[pipeline] WorldPop demographic layer: restrict column "
            f"{restrict_to_population_column!r} not present on h3_grid at all -- "
            "filling every cell (no census coverage to restrict to)"
        )
        # no census at all: fill every cell
        covered_mask = None
    else:
        covered_mask = h3_grid[restrict_to_population_column].notna().to_numpy()
        print(
            f"[pipeline] WorldPop demographic layer: restricting fill to "
            f"{int(covered_mask.sum())}/{len(h3_grid)} h3 cells with real "
            f"{restrict_to_population_column!r} census coverage"
        )

    import gc

    from pycensus.demography.population.worldwide.worldpop.h3 import worldpop_raster_to_h3_fast as worldpop_raster_to_h3
    from concurrent.futures import ThreadPoolExecutor

    cells_all = h3_grid["h3_cell"]

    def _one_layer(feature: str) -> tuple[str, np.ndarray]:
        """The h3 values of one WorldPop layer: independent of the other layers, so they run side by side (raster reads and polars release the GIL)."""
        col = f"worldpop_{feature}"
        print(f"[pipeline] WorldPop demographic layer: downloading/deriving '{feature}' raster (year={year})", flush=True)
        tif_path = download_worldpop_layer(aoi, year, feature, folder=str(cache_dir), raw_folder=_shared_worldpop_dir())
        # Area-weighted, mass-conserving resample, as in `_join_worldpop_global_schema`.
        layer_h3 = worldpop_raster_to_h3(tif_path, resolution=resolution, value_col=col)
        layer_series = layer_h3.to_pandas().set_index("h3_cell")[col]
        return col, cells_all.map(layer_series).to_numpy(dtype=float)

    workers = max(1, min(len(features), int(os.environ.get("CS_LAYER_WORKERS", "4"))))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_one_layer, features))
    for col, values in results:
        if covered_mask is not None:
            values = np.where(covered_mask, values, np.nan)
        if col in h3_grid.columns:
            existing = h3_grid[col].to_numpy(dtype=float)
            h3_grid[col] = np.where(np.isnan(existing), values, existing)
        else:
            h3_grid[col] = values
    del results
    gc.collect()

    h3_grid.index = original_index
    return h3_grid


def _raster_value_at_cells(tif: str | Path, cell_ids: Iterable) -> np.ndarray:
    """The value of the raster pixel under the centre of each H3 cell (NaN outside the raster)."""
    import h3ronpy
    import rasterio
    from h3ronpy.vector import cells_to_coordinates

    ids = np.asarray(h3ronpy.cells_parse([str(c) for c in cell_ids])).astype(np.uint64)
    co = cells_to_coordinates(ids)
    xy = list(zip(np.asarray(co.column("lng")), np.asarray(co.column("lat"))))
    with rasterio.open(tif) as src:
        v = np.fromiter((x[0] for x in src.sample(xy, masked=True)), dtype=float, count=len(xy)) if src.nodata is None else \
            np.array([float(x[0]) if not np.ma.is_masked(x[0]) else np.nan for x in src.sample(xy, masked=True)])
    return v
