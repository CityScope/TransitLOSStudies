"""Building, tiling and resampling of the H3 grids of a city."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from typing import Dict
from typing import Iterable
from typing import Iterator
from typing import List
from typing import Optional
from typing import Union
import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
from UrbanAccessAnalyzer import h3_ops
from transitlos.stats.potential import (
    unbuildable_for_cells,
    equity_flag,
    equity_flag_from_thresholds,
    equity_flag_thresholds,
)
import contextlib

from ..params import StudyParams
from .base import (
    CENSUS_RESIDENTS_COLUMN,
    _census_population_column,
)
from .column_names import (
    _census_columns,
    _population_column,
    _worldpop_population_column,
    development_density_column,
)
from .gba import (
    GBA_POPULATION_COLUMN,
    GBA_VS_CENSUS_COLUMNS,
    _add_gba_vs_census,
)
from .h3_resample import (
    _resample_h3,
    _resample_h3_chunked,
)
from .map_fields import (
    _order_map_fields,
    _order_map_fields_polars,
)
from .population import (
    _add_derived_density_columns,
    _add_derived_density_columns_polars,
    _add_pop_workplaces_columns,
    _add_pop_workplaces_columns_polars,
    _cell_area_m2,
    _cell_area_m2_series,
    _filter_populated_polars,
    _finalize_population_columns,
    _finalize_population_columns_polars,
    _native_density_rule,
    filter_populated,
)
from .shares import (
    _add_share_columns,
    _add_share_columns_polars,
)
from .worldpop import (
    _add_worldpop_outside_census_columns,
    _add_worldpop_outside_census_columns_polars,
)


def _urbanization_smod(cells: Iterable) -> np.ndarray:
    """GHSL degree-of-urbanization code of the 1 km cell under each H3 cell centre."""
    import h3
    from pycensus.land import urbanization

    ll = np.array([h3.cell_to_latlng(str(c)) for c in cells])
    return urbanization.sample_smod(ll[:, 1], ll[:, 0])


def prepare_grid_for_map(gdf: gpd.GeoDataFrame, uses_census: bool, worldpop_only_population: bool = False) -> gpd.GeoDataFrame:
    """Add share, density and population columns to a grid, relative ones first.

    Args:
        gdf: H3 grid.
        uses_census: Add census shares.
        worldpop_only_population: Population comes from WorldPop only.

    Returns:
        The grid with ordered columns.
    """
    if "level_of_service" in gdf.columns:
        # Normalize -0.0, which popups print as "-0.00".
        gdf["level_of_service"] = gdf["level_of_service"].to_numpy(dtype=float) + 0.0
    if uses_census:
        gdf = _add_share_columns(gdf)
    if "h3_cell" in gdf.columns and "urbanization_smod" not in gdf.columns:
        gdf["urbanization_smod"] = _urbanization_smod(gdf["h3_cell"])
    # Applies wherever a workplaces count exists.
    gdf = _add_pop_workplaces_columns(gdf)
    gdf = _add_derived_density_columns(gdf)
    gdf = _add_worldpop_outside_census_columns(gdf)
    gdf = _finalize_population_columns(gdf, uses_census, worldpop_only_population)
    if GBA_VS_CENSUS_COLUMNS[0] not in gdf.columns:   # Hamburg names census_residents only when finalized
        gdf = _add_gba_vs_census(gdf)
    return _order_map_fields(gdf)


def read_h3_grid_table(path: Union[str, Path]) -> pl.DataFrame:
    """Read a cached `h3_grid.parquet` without geometry (much less memory than GeoPandas)."""
    import pyarrow.parquet as pq

    skip = {"geometry", "__index_level_0__"}
    columns = [c for c in pq.ParquetFile(str(path)).schema_arrow.names if c not in skip]
    return pl.read_parquet(str(path), columns=columns)


def h3_grid_to_gdf(df: pl.DataFrame) -> gpd.GeoDataFrame:
    """Add hexagon geometry to an H3 table."""
    return h3_ops.to_gdf(df, h3_column="h3_cell")


def _add_h3_columns_polars(df: pl.DataFrame) -> pl.DataFrame:
    """Polars version of `_add_h3_grid` without geometry: `area_m2` and `pop_density` (people/km2)."""
    if "level_of_service" in df.columns:
        df = df.with_columns(pl.col("level_of_service").fill_null(0.0))
    area_m2 = _cell_area_m2_series(df["h3_cell"])
    return df.with_columns(
        pl.Series("area_m2", area_m2),
        (pl.col("population") / pl.Series("area_m2", area_m2 / 1e6)).alias("pop_density"),
    )


def _prepare_grid_polars(
    df: pl.DataFrame, uses_census: bool, equity_thresholds: Union[None, dict, str] = None,
    worldpop_only_population: bool = False,
) -> pl.DataFrame:
    """Polars version of `prepare_grid_for_map`, occupancy filter and `equity_flag`.

    `equity_thresholds`: None splits on these rows; "skip" adds no flag (one tile is the wrong scope); a dict applies whole-resolution thresholds.
    """
    if "level_of_service" in df.columns:
        # Normalize -0.0 -> 0.0; see `prepare_grid_for_map`.
        df = df.with_columns(pl.col("level_of_service").cast(pl.Float64) + 0.0)
    if uses_census:
        df = _add_share_columns_polars(df)
    if "h3_cell" in df.columns and "urbanization_smod" not in df.columns:
        df = df.with_columns(pl.Series("urbanization_smod", _urbanization_smod(df["h3_cell"].to_list()), dtype=pl.Int16))
    if "unbuildable_share" not in df.columns and "h3_cell" in df.columns:   # parks, water, protected land, forest (PTLOS_LANDUSE_CELLS)
        from transitlos.stats.potential import unbuildable_for_cells

        ub = unbuildable_for_cells(df["h3_cell"].to_list())
        if ub is not None:
            df = df.with_columns(pl.Series("unbuildable_share", ub))
    df = _add_pop_workplaces_columns_polars(df)
    df = _add_derived_density_columns_polars(df)
    df = _add_worldpop_outside_census_columns_polars(df)
    df = _finalize_population_columns_polars(df, uses_census, worldpop_only_population)
    if GBA_VS_CENSUS_COLUMNS[0] not in df.columns and GBA_POPULATION_COLUMN in df.columns and CENSUS_RESIDENTS_COLUMN in df.columns:
        g = pl.col(GBA_POPULATION_COLUMN).cast(pl.Float64).fill_null(0.0).fill_nan(0.0)
        c = pl.col(CENSUS_RESIDENTS_COLUMN).cast(pl.Float64).fill_null(0.0).fill_nan(0.0)
        over, under = pl.max_horizontal(g - c, pl.lit(0.0)), pl.max_horizontal(c - g, pl.lit(0.0))
        df = df.with_columns(over.alias(GBA_VS_CENSUS_COLUMNS[0]), under.alias(GBA_VS_CENSUS_COLUMNS[1]))
        df = df.with_columns(pl.when(g != 0).then(pl.col(GBA_VS_CENSUS_COLUMNS[0]) / g).otherwise(0.0).alias(GBA_VS_CENSUS_COLUMNS[2]),
                             pl.when(c != 0).then(pl.col(GBA_VS_CENSUS_COLUMNS[1]) / c).otherwise(0.0).alias(GBA_VS_CENSUS_COLUMNS[3]))
    df = _order_map_fields_polars(df)
    df = _filter_populated_polars(df)
    if equity_thresholds == "skip":
        return df
    density = df[development_density_column(df)].cast(pl.Float64).to_numpy()
    access = df["level_of_service"].cast(pl.Float64).to_numpy()
    pop_col = _population_column(df)
    population = df[pop_col].cast(pl.Float64).to_numpy() if pop_col else np.zeros(df.height)
    if equity_thresholds is None:
        flags = equity_flag(density, access, population)
    else:
        flags = equity_flag_from_thresholds(density, access, population, equity_thresholds, cells=df["h3_cell"].to_list())
    return df.with_columns(pl.Series("equity_flag", flags))


def build_h3_by_resolution(
    h3_grid: Any, params: StudyParams, uses_census: bool, worldpop_only_population: bool = False
) -> dict[int, gpd.GeoDataFrame]:
    """Build {resolution: grid} for the map, each resampled from the native grid with its own shares and `equity_flag`.

    A Polars input (`read_h3_grid_table`) is much lighter: geometry is built last, only for surviving cells.

    Args:
        h3_grid: Native grid, GeoDataFrame or Polars.
        params: Study parameters (resolutions, occupancy minimum).
        uses_census: Add census shares.
        worldpop_only_population: Population comes from WorldPop only.

    Returns:
        {resolution: GeoDataFrame}.
    """
    # `_census_columns` also finds columns renamed to global schema names.
    h3_grid = _native_density_rule(h3_grid, getattr(params, "h3_occupancy_min_per_km2", 10.0))
    census_cols = _census_columns(h3_grid)
    # Hamburg: keep `population_worldpop`, else coarser levels fall back to `destatis_population`.
    census_cols += [c for c in ("population_worldpop",) if c in h3_grid.columns and c not in census_cols]
    resolutions = list(
        dict.fromkeys([params.h3_resolution, params.stats_h3_resolution, *params.map_h3_resolutions])
    )
    native_is_polars = isinstance(h3_grid, pl.DataFrame)
    # Coarse first with Polars: the native geometry is built last.
    order = (
        [r for r in resolutions if r != params.h3_resolution] + [params.h3_resolution]
        if native_is_polars
        else resolutions
    )

    by_resolution: dict[int, gpd.GeoDataFrame] = {}
    for res in order:
        if native_is_polars:
            # Return freed memory to the OS before each resolution.
            import gc as _gc
            _gc.collect()
            try:
                import ctypes
                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception:
                pass
            # Tabular path: geometry is built once, for surviving rows.
            if res == params.h3_resolution:
                table = h3_grid
            elif getattr(params, "isochrone_chunk_h3_resolution", None) is not None:
                table = _add_h3_columns_polars(
                    _resample_h3_chunked(
                        h3_grid, target_resolution=res, sum_cols=census_cols,
                        chunk_h3_resolution=params.isochrone_chunk_h3_resolution,
                    )
                )
            else:
                table = _add_h3_columns_polars(
                    _resample_h3(h3_grid, target_resolution=res, sum_cols=census_cols)
                )
            prepared = _prepare_grid_polars(table, uses_census, worldpop_only_population=worldpop_only_population)
            by_resolution[res] = h3_grid_to_gdf(prepared)
            continue

        if res == params.h3_resolution:
            grid = prepare_grid_for_map(h3_grid, uses_census, worldpop_only_population=worldpop_only_population)
        else:
            grid = prepare_grid_for_map(
                _add_h3_grid(_resample_h3(h3_grid, target_resolution=res, sum_cols=census_cols)), uses_census,
                worldpop_only_population=worldpop_only_population,
            )
        # Filter before `equity_flag` so empty cells do not distort its fit.
        grid = filter_populated(grid, positive_only=True)
        # Population+workplaces density where workplaces exist.
        pop_col = _population_column(grid)
        grid["equity_flag"] = equity_flag(
            grid[development_density_column(grid)].to_numpy(),
            grid["level_of_service"].to_numpy(),
            grid[pop_col].to_numpy() if pop_col else np.zeros(len(grid)),
        )
        by_resolution[res] = grid
    # Restore native-first key order.
    return {res: by_resolution[res] for res in resolutions}


def _h3_tile_stage1_worker(
    table_ipc_bytes: bytes,
    tile_id: str,
    resolutions: List[int],
    native_resolution: int,
    census_cols: List[str],
    uses_census: bool,
    staging_dir: str,
    worldpop_only_population: bool = False,
) -> Dict[int, str]:
    """Resample and derive all columns of one tile (without `equity_flag`), one staging parquet per resolution.

    Exact while the tile resolution is <= every target resolution.
    """
    import io

    table = pl.read_ipc(io.BytesIO(table_ipc_bytes))
    paths: Dict[int, str] = {}
    for res in resolutions:
        if res == native_resolution:
            resampled = table
        else:
            resampled = _add_h3_columns_polars(
                _resample_h3(table, target_resolution=res, sum_cols=census_cols)
            )
        prepared = _prepare_grid_polars(
            resampled, uses_census, equity_thresholds="skip", worldpop_only_population=worldpop_only_population
        )
        res_dir = Path(staging_dir) / f"res{res}"
        res_dir.mkdir(parents=True, exist_ok=True)
        out_path = str(res_dir / f"_staging_tile_{tile_id}.parquet")
        prepared.write_parquet(out_path)
        paths[res] = out_path
    return paths


def _h3_tile_stage2_worker(
    staging_path: str, tile_id: str, res: int, uses_census: bool, thresholds: Optional[dict], output_dir: str,
    densities_path: Optional[str] = None,
) -> str:
    """Add whole-resolution densities and `equity_flag` to one staging tile, build geometry and write the final GeoParquet."""
    df = pl.read_parquet(staging_path)
    if densities_path:   # the neighbourhood densities of the whole resolution (stage 1 only saw this tile's cells)
        dens = pl.read_parquet(densities_path)
        cols = [c for c in dens.columns if c != "h3_cell"]
        df = df.drop([c for c in cols if c in df.columns]).join(dens.filter(pl.col("h3_cell").is_in(df["h3_cell"])), on="h3_cell", how="left")
    if "equity_flag" not in df.columns:
        density = df[development_density_column(df)].cast(pl.Float64).to_numpy()
        access = df["level_of_service"].cast(pl.Float64).to_numpy()
        pop_col = _population_column(df)
        population = df[pop_col].cast(pl.Float64).to_numpy() if pop_col else np.zeros(df.height)
        flags = equity_flag_from_thresholds(density, access, population, thresholds, cells=df["h3_cell"].to_list())
        df = df.with_columns(pl.Series("equity_flag", flags))
    gdf = h3_grid_to_gdf(df)
    res_dir = Path(output_dir) / f"res{res}"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_path = str(res_dir / f"tile_{tile_id}.parquet")
    gdf.to_parquet(out_path)
    try:
        os.remove(staging_path)
    except OSError:
        pass
    return out_path


def _run_tile_stage1(
    partitions: dict, resolutions: List[int], native_resolution: int, census_cols: List[str], uses_census: bool,
    staging_dir: str, max_workers: Optional[int], worldpop_only_population: bool,
) -> tuple:
    """Run stage 1 over the tiles; returns (workers, use_pool, {resolution: [(tile_id, staging_path)]})."""

    def _to_ipc_bytes(table: pl.DataFrame) -> bytes:
        """Serialize a table to Arrow IPC bytes."""
        import io

        buf = io.BytesIO()
        table.write_ipc(buf)
        return buf.getvalue()

    workers = max_workers if max_workers is not None else os.cpu_count()
    tile_items = list(partitions.items())
    use_pool = bool(workers and workers > 1 and len(tile_items) > 1)

    if use_pool:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            futures = [
                pool.submit(
                    _h3_tile_stage1_worker,
                    _to_ipc_bytes(table), tile_id, resolutions, native_resolution,
                    census_cols, uses_census, staging_dir, worldpop_only_population,
                )
                for tile_id, table in tile_items
            ]
            stage1_results = [f.result() for f in futures]
    else:
        stage1_results = [
            _h3_tile_stage1_worker(
                _to_ipc_bytes(table), tile_id, resolutions, native_resolution,
                census_cols, uses_census, staging_dir, worldpop_only_population,
            )
            for tile_id, table in tile_items
        ]

    # {res: [(tile_id, staging_path), ...]}
    staging_by_res: Dict[int, List[tuple]] = {res: [] for res in resolutions}
    for (tile_id, _table), result in zip(tile_items, stage1_results):
        for res, path in result.items():
            staging_by_res[res].append((tile_id, path))

    return workers, use_pool, staging_by_res


def _tile_thresholds(resolutions: List[int], staging_by_res: Dict[int, List[tuple]]) -> Dict[int, Optional[dict]]:
    """Whole-resolution `equity_flag` thresholds from a lazy scan of three columns."""
    thresholds_by_res: Dict[int, Optional[dict]] = {}
    for res in resolutions:
        paths = [p for _, p in staging_by_res[res]]
        if not paths:
            thresholds_by_res[res] = None
            continue
        one_tile = pl.read_parquet(paths[0])
        density_col = development_density_column(one_tile)
        pop_col = _population_column(one_tile)
        select_cols = [density_col, "level_of_service", "h3_cell"] + ([pop_col] if pop_col else [])
        scanned = pl.scan_parquet(paths).select(select_cols).collect()
        density = scanned[density_col].cast(pl.Float64).to_numpy()
        access = scanned["level_of_service"].cast(pl.Float64).to_numpy()
        population = scanned[pop_col].cast(pl.Float64).to_numpy() if pop_col else np.zeros(scanned.height)
        thresholds_by_res[res] = equity_flag_thresholds(density, access, population, cells=scanned["h3_cell"].to_list())

    return thresholds_by_res


def _tile_densities(
    resolutions: List[int], staging_by_res: Dict[int, List[tuple]], staging_dir: str,
) -> Dict[int, Optional[str]]:
    """Neighbourhood densities per resolution, over all its cells (tile borders have neighbours in other tiles)."""
    from transitlos.access.neighbourhood import DENSITY_RADII, density_within_multi
    densities_by_res: Dict[int, Optional[str]] = {}
    for res in resolutions:
        paths = [p for _, p in staging_by_res[res]]
        densities_by_res[res] = None
        if not paths:
            continue
        one_tile = pl.read_parquet(paths[0], n_rows=1)
        pc = _census_population_column(one_tile) or _worldpop_population_column(one_tile)
        if pc is None or DENSITY_RADII[0][0] not in one_tile.columns:
            continue
        # default buffers from the best census population; worldpop_/gba_ variants keep the source in the name
        wp = _worldpop_population_column(one_tile)
        from transitlos.access.neighbourhood import buffer_column
        variants = [("", "population", pc)] + ([("worldpop_", "worldpop_population", wp)] if wp is not None else []) + ([("gba_", "gba_population", GBA_POPULATION_COLUMN)] if GBA_POPULATION_COLUMN in one_tile.columns else [])
        want = sorted({c for _, _, c in variants})
        cells = pl.scan_parquet(paths).select(["h3_cell", *want]).collect()
        series = []
        for prefix, base, col in variants:
            dv = density_within_multi(cells["h3_cell"].cast(pl.Utf8).to_numpy(), cells[col].cast(pl.Float64).fill_null(0.0).to_numpy(), [r for _, r in DENSITY_RADII])
            series += [pl.Series(buffer_column(base, r), v) for (_, r), v in zip(DENSITY_RADII, dv)]
        out = str(Path(staging_dir) / f"densities_res{res}.parquet")
        cells.select("h3_cell").with_columns(series).write_parquet(out)
        densities_by_res[res] = out

    return densities_by_res


def _run_tile_stage2(
    resolutions: List[int], staging_by_res: Dict[int, List[tuple]], uses_census: bool, thresholds_by_res: dict,
    output_dir: str, densities_by_res: dict, use_pool: bool, workers: Optional[int],
) -> tuple:
    """Run stage 2 per (tile, resolution); returns (workplaces, final paths)."""
    stage2_workplaces = [
        (tile_id, res, path)
        for res in resolutions
        for tile_id, path in staging_by_res[res]
    ]
    if use_pool:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            futures = [
                pool.submit(
                    _h3_tile_stage2_worker,
                    path, tile_id, res, uses_census, thresholds_by_res[res], output_dir, densities_by_res[res],
                )
                for tile_id, res, path in stage2_workplaces
            ]
            final_paths = [f.result() for f in futures]
    else:
        final_paths = [
            _h3_tile_stage2_worker(path, tile_id, res, uses_census, thresholds_by_res[res], output_dir, densities_by_res[res])
            for tile_id, res, path in stage2_workplaces
        ]

    return stage2_workplaces, final_paths


def build_h3_by_resolution_chunked(
    h3_grid: pl.DataFrame,
    params: StudyParams,
    uses_census: bool,
    output_dir: str,
    max_workers: Optional[int] = None,
    worldpop_only_population: bool = False,
) -> Dict[int, List[str]]:
    """`build_h3_by_resolution` per H3 tile, so no process holds the whole city grid.

    Per tile resample, then whole-resolution thresholds and neighbourhood densities, then geometry per tile.

    Args:
        h3_grid: Geometry-free Polars H3 table.
        params: `chunked_h3_output` is the tile resolution; targets as in `build_h3_by_resolution`.
        uses_census: Add census shares.
        output_dir: Folder of `res<R>/tile_<id>.parquet`.
        max_workers: Processes (default all CPUs); 1 runs in-process.
        worldpop_only_population: Population comes from WorldPop only.

    Returns:
        {resolution: [tile paths]}.

    Raises:
        TypeError: `h3_grid` is not Polars.
        ValueError: tile resolution unset or finer than a target resolution.
    """
    from geohierarchy.chunked_h3_grid import partition_h3_table

    if not isinstance(h3_grid, pl.DataFrame):
        raise TypeError(
            "build_h3_by_resolution_chunked requires a geometry-free Polars "
            "h3_grid table (e.g. read_h3_grid_table's output), not a GeoDataFrame -- "
            "materializing a GeoDataFrame for the whole city is exactly what this "
            "function exists to avoid."
        )
    tile_resolution = params.chunked_h3_output
    if tile_resolution is None:
        raise ValueError("params.chunked_h3_output must be set to use build_h3_by_resolution_chunked")

    census_cols = _census_columns(h3_grid)
    # Hamburg: keep `population_worldpop`, else coarser levels fall back to `destatis_population`.
    census_cols += [c for c in ("population_worldpop",) if c in h3_grid.columns and c not in census_cols]
    resolutions = list(
        dict.fromkeys([params.h3_resolution, params.stats_h3_resolution, *params.map_h3_resolutions])
    )
    if any(tile_resolution > res for res in resolutions):
        raise ValueError(
            f"chunked_h3_output tile resolution ({tile_resolution}) must be <= every target "
            f"resolution {sorted(resolutions)} -- otherwise a single coarse output cell's "
            "children could straddle two tiles, and per-tile resampling would no longer be exact."
        )

    partitions = partition_h3_table(h3_grid, tile_resolution, h3_col="h3_cell")
    by_resolution: Dict[int, List[str]] = {res: [] for res in resolutions}
    if not partitions:
        return by_resolution

    staging_dir = str(Path(output_dir) / "_staging")
    workers, use_pool, staging_by_res = _run_tile_stage1(
        partitions, resolutions, params.h3_resolution, census_cols, uses_census, staging_dir, max_workers,
        worldpop_only_population,
    )
    thresholds_by_res = _tile_thresholds(resolutions, staging_by_res)
    densities_by_res = _tile_densities(resolutions, staging_by_res, staging_dir)
    stage2_workplaces, final_paths = _run_tile_stage2(
        resolutions, staging_by_res, uses_census, thresholds_by_res, output_dir, densities_by_res, use_pool, workers,
    )

    for (tile_id, res, _path), final_path in zip(stage2_workplaces, final_paths):
        by_resolution[res].append(final_path)

    try:
        import shutil

        shutil.rmtree(staging_dir, ignore_errors=True)
    except OSError:
        pass

    return by_resolution


def _concat_gdf_parquets(paths: list[str]) -> gpd.GeoDataFrame:
    """Merge the per-tile GeoParquet files of one resolution."""
    frames = [gpd.read_parquet(p) for p in paths]
    return gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)


def _add_h3_grid(pop_h3: pl.DataFrame) -> gpd.GeoDataFrame:
    """Add hexagon geometry, `area_m2` and `pop_density` (people/km2) to an H3 population table.

    Cells without a score get level of service 0.
    """
    grid = h3_ops.to_gdf(pop_h3, h3_column="h3_cell")
    if "level_of_service" in grid.columns:
        # A cell reached by no street score has no transit access: 0, not null.
        grid["level_of_service"] = grid["level_of_service"].fillna(0.0)
    grid["area_m2"] = grid["h3_cell"].map(_cell_area_m2)
    grid["pop_density"] = grid["population"] / (grid["area_m2"] / 1e6)
    return grid


@contextlib.contextmanager
def _tile_worker_cap(tile_workers: Optional[int]) -> Iterator[None]:
    """Cap tile-build threads (RAYON_NUM_THREADS for freestiler, and `os.cpu_count`) within the context."""
    if tile_workers is None:
        yield
        return
    _n = max(1, int(tile_workers))
    _orig = os.cpu_count
    os.cpu_count = lambda _n=_n: _n
    _orig_rayon = os.environ.get("RAYON_NUM_THREADS")
    os.environ["RAYON_NUM_THREADS"] = str(_n)
    print(f"[pipeline] tile pool capped at {_n} worker(s) (RAYON_NUM_THREADS={_n})")
    try:
        yield
    finally:
        os.cpu_count = _orig
        if _orig_rayon is None:
            os.environ.pop("RAYON_NUM_THREADS", None)
        else:
            os.environ["RAYON_NUM_THREADS"] = _orig_rayon


def refresh_landuse_flags(h3_by_resolution: dict, city_dir: Union[str, Path]) -> None:
    """Add `unbuildable_share` from `results/landuse_cells.parquet` and recompute `equity_flag` in place (no-op without the file)."""
    path = Path(city_dir) / "results" / "landuse_cells.parquet"
    if not path.is_file():
        return
    os.environ["PTLOS_LANDUSE_CELLS"] = str(path)
    for res, g in h3_by_resolution.items():
        if "h3_cell" not in g.columns or "level_of_service" not in g.columns:
            continue
        cells = [c if isinstance(c, str) else format(int(c), "x") for c in g["h3_cell"]]
        g["unbuildable_share"] = unbuildable_for_cells(cells)
        pl_df = pl.from_pandas(g.drop(columns="geometry").head(1))
        dcol = development_density_column(pl_df)
        pcol = _population_column(pl_df)
        density = g[dcol].to_numpy(float)
        los = g["level_of_service"].to_numpy(float)
        pop = g[pcol].to_numpy(float) if pcol else np.zeros(len(g))
        th = equity_flag_thresholds(density, los, pop, cells=cells)
        g["equity_flag"] = equity_flag_from_thresholds(density, los, pop, th, cells=cells)
