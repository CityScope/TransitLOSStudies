"""Partial rebuilds: census only, map only, development tiles only."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional
import geopandas as gpd
import pandas as pd
from ..config import CityConfig
from ..city_core import resolve_core_boundary
from ..params import StudyParams

from .areas import (
    _inject_area_outlines,
    _inject_core_outline,
    _load_aoi_gdf,
    _load_area_unions,
    _stats_by_area,
)
from .base import (
    MAP_CENSUS_LEVELS,
)
from .census_geometries import (
    _census_geometries_with_score,
    _map_layers,
)
from .census_join import (
    _join_census,
    _join_jobs,
    _join_polygon_stats_lightweight,
)
from .checkpoints import (
    _map_routes_gdf_for_display,
    _read_map_inputs_checkpoint,
    _write_map_inputs_checkpoint,
)
from .column_names import (
    CENSUS_WORLDPOP_GAPFILL_POPULATION_COLUMN,
    WORLDPOP_ONLY_POPULATION_CITIES,
    _census_columns,
    _register_relative_fields,
    _rename_canonical_columns,
    _set_bare_source_file,
)
from .development import (
    development_gdf_for_map,
)
from .exports import (
    _export_downloads,
    _write_rescale_factors,
)
from .gba import (
    _add_gba_vs_census,
    _gba_cache_root,
)
from .h3_grid import (
    refresh_landuse_flags,
    _tile_worker_cap,
    build_h3_by_resolution,
    read_h3_grid_table,
)
from .join_support import (
    _remember_skip,
    _set_floor_area,
    _stops_with_stop_table,
)
from .loaders_us import (
    _join_race,
)
from .map_fields import (
    _apply_map_field_policy,
    _ensure_worldpop_shares,
    _fix_part_columns,
    filter_map_columns,
)
from .population import (
    _prune_cells_without_people,
)
from .shares import (
    _share_column_sources,
    _write_census_metadata_json,
)
from .stages import (
    _finish_pipeline_stages,
)
from .worldpop import (
    _add_worldpop_demographic_layers,
    _add_worldpop_gapfill,
    _filter_cells_touching_country_border,
    _worldpop_year_from_filename,
)


def _rejoin_census(h3_grid: gpd.GeoDataFrame, city_dir: Path, config: CityConfig, params: StudyParams, census_dir: Path, aoi_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """The grid with its census columns dropped and joined again."""
    # the grid is input and output: drop old census columns (not WorldPop `population`), else they stay
    stale_census_cols = [c for c in _census_columns(h3_grid) if c in h3_grid.columns]
    if stale_census_cols:
        print(
            f"[pipeline:{config.key}] refresh_census_only: dropping {len(stale_census_cols)} stale "
            "census column(s) from a previous run before re-joining fresh"
        )
        h3_grid = h3_grid.drop(columns=stale_census_cols)

    print(f"[pipeline:{config.key}] joining census attributes for country={config.country!r} ({len(params.census_levels)} levels)")
    # joins are never chunked: a polygon across chunks would be counted once per chunk
    _remember_skip(config)
    _set_floor_area(config, aoi_gdf, params.h3_resolution, _gba_cache_root(census_dir))
    h3_grid = _join_polygon_stats_lightweight(
        _join_census, h3_grid, aoi_gdf, config.census_states, params.census_levels, census_dir,
        country=config.country, census_module=config.census_module,
    )
    print(f"[pipeline:{config.key}] joining decennial race/ethnicity attributes")
    h3_grid = _join_polygon_stats_lightweight(_join_race, h3_grid, aoi_gdf, config.census_states, census_dir, country=config.country)
    print(f"[pipeline:{config.key}] joining LODES WAC workplaces counts")
    try:
        h3_grid = _join_polygon_stats_lightweight(_join_jobs, h3_grid, aoi_gdf, config.census_states, census_dir, country=config.country)
    except Exception as exc:  # pragma: no cover - LODES availability varies by state/year
        print(f"[pipeline] skipping LODES workplaces join: {exc}")
    h3_grid = _rename_canonical_columns(h3_grid)
    h3_grid = _prune_cells_without_people(h3_grid, config)

    if config.exclude_cells_touching_country_border:
        h3_grid = _filter_cells_touching_country_border(
            h3_grid, config.border_country_geocode_name, city_dir / "border_clip"
        )
    return h3_grid


def _refill_worldpop(h3_grid: gpd.GeoDataFrame, city_dir: Path, config: CityConfig, params: StudyParams, aoi_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """The grid with the WorldPop census gap-fill and demographic layers."""
    if config.census_worldpop_gapfill:
        gapfill_pop_col = CENSUS_WORLDPOP_GAPFILL_POPULATION_COLUMN.get(config.country)
        if gapfill_pop_col is None:
            print(
                f"[pipeline:{config.key}] census_worldpop_gapfill is set but country={config.country!r} "
                "has no entry in CENSUS_WORLDPOP_GAPFILL_POPULATION_COLUMN -- skipping"
            )
        else:
            print(f"[pipeline:{config.key}] WorldPop census gap-fill enabled -- filling uncovered h3 cells")
            h3_grid = _add_worldpop_gapfill(
                h3_grid, aoi_gdf, params.h3_resolution,
                _worldpop_year_from_filename(config.worldpop_filename),
                city_dir / "worldpop_gapfill", gapfill_pop_col,
            )

    if os.environ.get("CS_TRANSITLOS_SKIP_WORLDPOP") == "1" or not config.worldpop_layers:
        print(f"[pipeline:{config.key}] skipping WorldPop demographic layers")
    else:
        # The WorldPop demographic layers fill every cell WorldPop covers, census or not.
        demographic_restrict_col = None
        print(
            f"[pipeline:{config.key}] joining WorldPop demographic layers (worldpop_* columns), "
            f"restricted to real census coverage via {demographic_restrict_col!r}"
            if demographic_restrict_col is not None
            else f"[pipeline:{config.key}] joining WorldPop demographic layers (worldpop_* columns) onto full grid"
        )
        h3_grid = _add_worldpop_demographic_layers(
            h3_grid, aoi_gdf, params.h3_resolution,
            _worldpop_year_from_filename(config.worldpop_filename),
            city_dir / "worldpop_demographic",
            restrict_to_population_column=demographic_restrict_col,
        )
    return h3_grid


def refresh_census_only(
    city_dir: Path,
    config: CityConfig,
    params: StudyParams,
    census_root: Optional[Path] = None,
    tile_workers: Optional[int] = 4,
) -> None:
    """Redo only the census join, statistics and map from the cached results.

    For an area that gets census support after a WorldPop-only run: stops, access edges and
    `results/metro/h3_grid.parquet` are reused; downstream is `_finish_pipeline_stages`.

    Args:
        city_dir: Folder of the city.
        config: Area configuration.
        params: Pipeline parameters.
        census_root: Census cache folder; default `<city_dir>/uscensus`.
        tile_workers: Parallel tile workers.

    Raises:
        FileNotFoundError: No cached full run.
    """
    city_dir = Path(city_dir)
    census_dir = Path(census_root) if census_root is not None else city_dir / "uscensus"
    census_dir.mkdir(parents=True, exist_ok=True)

    if not config.uses_census:
        print(
            f"[pipeline:{config.key}] refresh_census_only: config.uses_census is still False "
            "(census module not wired up / not supported for this country yet) -- nothing to refresh"
        )
        return

    _set_bare_source_file(city_dir)
    stops_path = city_dir / "results" / "stops.parquet"
    access_path = city_dir / "results" / "access_edges.parquet"
    h3_grid_path = city_dir / "results" / "metro" / "h3_grid.parquet"
    for p in (stops_path, access_path, h3_grid_path):
        if not p.is_file():
            raise FileNotFoundError(
                f"refresh_census_only requires a prior full run's cached output at {p}, "
                "but it doesn't exist -- run the full pipeline (run.py with no flags) first."
            )

    aoi_gdf = _load_aoi_gdf(city_dir, config)
    print(f"[pipeline:{config.key}] refresh_census_only: loading cached stops + h3 grid (skipping GTFS/network/isochrones)")
    stops = gpd.read_parquet(stops_path)
    access_gdf = access_path  # lazy, matches run_city_study's reuse_cached_los path
    h3_grid = gpd.read_parquet(h3_grid_path)

    h3_grid = _rejoin_census(h3_grid, city_dir, config, params, census_dir, aoi_gdf)
    h3_grid = _refill_worldpop(h3_grid, city_dir, config, params, aoi_gdf)

    _finish_pipeline_stages(
        city_dir, config, params, census_dir, aoi_gdf, h3_grid, stops, access_gdf,
        tile_workers=tile_workers, run_stats=True,
    )


def _recompute_map_inputs(city_dir: Path, config: CityConfig, params: StudyParams, census_dir: Path, h3_grid_path: Path, stops: gpd.GeoDataFrame) -> tuple:
    """Resample, census geometries, route lines and downloads from the cached grid; writes the map-inputs checkpoint."""
    print(f"[pipeline:{config.key}] loading cached results")
    h3_table = read_h3_grid_table(h3_grid_path)
    aoi_gdf = _load_aoi_gdf(city_dir, config)

    print(f"[pipeline:{config.key}] resampling H3 resolutions (cheap, from cache)")
    h3_by_resolution = build_h3_by_resolution(
    h3_table, params, config.uses_census, worldpop_only_population=config.key in WORLDPOP_ONLY_POPULATION_CITIES
    )
    _write_rescale_factors(city_dir)
    del h3_table
    import gc as _gc
    _gc.collect()
    h3_grid = h3_by_resolution[params.h3_resolution]
    stats_grid = h3_by_resolution[params.stats_h3_resolution]

    core_boundary = resolve_core_boundary(
        config.display_name, config.country == "USA",
        state=config.census_states[0] if config.census_states else None,
        geocode_name=config.geocode_name,
        core_file=city_dir / "core.gpkg",
    )
    core_union = core_boundary.union_all()
    stats_core_mask = stats_grid.geometry.centroid.to_crs(4326).within(core_union)

    census_by_level = None
    if config.uses_census:
        print(f"[pipeline:{config.key}] aggregating level_of_service onto census geometries")
        census_by_level = _census_geometries_with_score(
            h3_grid, aoi_gdf, config.census_states, MAP_CENSUS_LEVELS, census_dir,
            country=config.country, census_module=config.census_module,
            chunk_h3_resolution=params.isochrone_chunk_h3_resolution,
            worldpop_only_population=config.key in WORLDPOP_ONLY_POPULATION_CITIES,
        )

    from transitlos.map import build_route_lines

    print(f"[pipeline:{config.key}] building transit-line geometry from GTFS")
    # the routes download keeps all routes; the map layer hides straight-line ones
    routes_lines_gdf = build_route_lines(
        [p for p in sorted((city_dir / "gtfs").iterdir()) if p.is_dir()], aoi=aoi_gdf, exclude_no_shape_routes=False,
    )
    map_routes_gdf = _map_routes_gdf_for_display(routes_lines_gdf, city_dir)
    print(f"[pipeline:{config.key}]  -> {len(routes_lines_gdf)} route lines")

    for _frames in (h3_by_resolution, census_by_level or {}):   # the built-surface vs census columns in the downloads too
        for _k in list(_frames):
            _frames[_k] = _add_gba_vs_census(_frames[_k])
    _fix_part_columns(city_dir, h3_by_resolution, census_by_level)
    downloads_manifest = _export_downloads(
        city_dir, h3_by_resolution, census_by_level, stops, routes_lines_gdf, core_union, core_boundary.crs,
        area_unions=_load_area_unions(city_dir),
    )
    _write_map_inputs_checkpoint(
        city_dir, h3_by_resolution, census_by_level, routes_lines_gdf, params.stats_h3_resolution, stats_core_mask,
    )
    return (h3_by_resolution, census_by_level, stats_grid, routes_lines_gdf, map_routes_gdf, downloads_manifest, core_boundary, stats_core_mask)


def _build_map_page(city_dir: Path, config: CityConfig, params: StudyParams, h3_by_resolution: dict, census_by_level: Optional[dict], stats_grid: gpd.GeoDataFrame,
                    stats_core_mask: object, stops: gpd.GeoDataFrame, access_gdf: gpd.GeoDataFrame, development_gdf: object, map_routes_gdf: gpd.GeoDataFrame,
                    downloads_manifest: dict, rebuild_tiles: bool, tile_workers: Optional[int], use_pmtiles: bool, enable_place_comparison: Optional[bool]) -> None:
    """Write `map.html` (and tiles) from the prepared layers."""
    from transitlos.map import build_city_map

    with _tile_worker_cap(tile_workers):
        _map_h3, _map_census, _map_edges, _map_dev = _map_layers(config, h3_by_resolution, census_by_level, access_gdf, development_gdf)
        build_city_map(
            h3_by_resolution=_map_h3,
            edges_gdf=_map_edges,
            tiles_dir=str(city_dir / "map_tiles"),
            out_html=str(city_dir / "map.html"),
            census_by_level=_map_census or None,
            stats_by_area=_stats_by_area(city_dir, stats_grid, stats_core_mask),
            is_us=config.uses_census,
            stops_gdf=stops,
            routes_gdf=map_routes_gdf,
            region=params.region,
            skip_tile_build=not rebuild_tiles,
            force_census_tiles=os.environ.get("CS_FORCE_CENSUS_TILES") == "1",   # only the census tiles again (their zoom bands changed), not the hexagons and circles
            development_gdf=_map_dev,
            include_streets=not getattr(config, "map_finest_only", False),
            include_development=not getattr(config, "map_finest_only", False),
            renderer=os.environ.get("TRANSITLOS_RENDERER", "maplibre"),
            use_pmtiles=use_pmtiles,
            enable_place_comparison=(
                enable_place_comparison if enable_place_comparison is not None else False
            ),
            downloads_manifest=downloads_manifest,
            share_source_map=_share_column_sources(stats_grid),
            country=config.country,
            empty_cells=pd.read_parquet(empty) if (empty := city_dir / "results" / "empty_cells.parquet").is_file() else None,
        )


def rebuild_map_only(
    city_dir: Path,
    config: CityConfig,
    params: StudyParams,
    census_root: Optional[Path] = None,
    rebuild_tiles: bool = False,
    tile_workers: Optional[int] = 4,
    build_pop_chunks: bool = False,
    use_pmtiles: bool = True,
    enable_place_comparison: Optional[bool] = None,
    style_only: bool = False,
) -> None:
    """Rebuild the map (and optionally tiles) from cached `results/*.parquet`, without statistics.

    Args:
        city_dir: Folder of the city.
        config: Area configuration.
        params: Pipeline parameters.
        census_root: Census cache folder; default `<city_dir>/uscensus`.
        rebuild_tiles: Draw the tiles again.
        tile_workers: Parallel tile workers.
        build_pop_chunks: Also write the res-11 population chunks of the editor.
        use_pmtiles: PMTiles archives.
        enable_place_comparison: Place comparison panel; None = off.
        style_only: Reuse the map-inputs checkpoint (written if missing): no resampling or downloads.

    Raises:
        FileNotFoundError: No cached full run.
    """
    _set_bare_source_file(city_dir)
    city_dir = Path(city_dir)
    census_dir = Path(census_root) if census_root is not None else city_dir / "uscensus"

    h3_grid_path = city_dir / "results" / "metro" / "h3_grid.parquet"
    access_path = city_dir / "results" / "access_edges.parquet"
    stops_path = city_dir / "results" / "stops.parquet"
    for p in (h3_grid_path, access_path, stops_path):
        if not p.is_file():
            raise FileNotFoundError(
                f"rebuild_map_only requires a prior full run's cached output at {p}, "
                "but it doesn't exist -- run the full pipeline (run.py with no flags) first."
            )

    if build_pop_chunks:
        from transitlos.map.pop_chunks import build_population_chunks_from_parquet

        print(f"[pipeline:{config.key}] building H3 res-11 population chunks for the editor")
        summary = build_population_chunks_from_parquet(str(h3_grid_path), str(city_dir / "pop_chunks"))
        print(f"[pipeline:{config.key}]  -> {summary}")

    access_gdf = gpd.read_parquet(access_path, columns=["level_of_service", "geometry"])
    stops = gpd.read_parquet(stops_path)
    stops = _stops_with_stop_table(city_dir, config, stops)

    checkpoint = _read_map_inputs_checkpoint(city_dir) if style_only else None
    downloads_manifest_path = city_dir / "results" / "downloads_manifest.json"
    if checkpoint is not None and downloads_manifest_path.is_file():
        print(f"[pipeline:{config.key}] style-only: reusing cached H3-resample/census-geometry/routes/downloads (pure I/O, no recompute)")
        h3_by_resolution, census_by_level, stats_grid, routes_lines_gdf, stats_core_mask = checkpoint
        refresh_landuse_flags(h3_by_resolution, city_dir)
        map_routes_gdf = _map_routes_gdf_for_display(routes_lines_gdf, city_dir)
        downloads_manifest = json.loads(downloads_manifest_path.read_text())
    else:
        if style_only:
            print(f"[pipeline:{config.key}] style-only: no checkpoint yet -- falling back to a full (slower) rebuild, which will write one for next time")
        (h3_by_resolution, census_by_level, stats_grid, routes_lines_gdf, map_routes_gdf, downloads_manifest, core_boundary, stats_core_mask) = _recompute_map_inputs(
            city_dir, config, params, census_dir, h3_grid_path, stops)

    print(
        f"[pipeline:{config.key}] rebuilding tiles + HTML" if rebuild_tiles
        else f"[pipeline:{config.key}] building map HTML only (skip_tile_build=True)"
    )

    _apply_map_field_policy()
    _ensure_worldpop_shares(h3_by_resolution)
    development_gdf = development_gdf_for_map(census_by_level)
    stats_grid = filter_map_columns(city_dir, h3_by_resolution, census_by_level, stats_grid)
    _register_relative_fields(city_dir)
    from transitlos.scenarios import goals as _goals
    _goals.set_goals(getattr(config, "goals", None))   # the study's own goals, else the defaults
    _build_map_page(city_dir, config, params, h3_by_resolution, census_by_level, stats_grid, stats_core_mask, stops, access_gdf, development_gdf, map_routes_gdf, downloads_manifest,
                    rebuild_tiles, tile_workers, use_pmtiles, enable_place_comparison)
    _write_census_metadata_json(city_dir, stats_grid, h3_by_resolution, census_by_level, config.country, _share_column_sources(stats_grid))
    if _load_area_unions(city_dir):
        _inject_area_outlines(city_dir)
    else:
        _inject_core_outline(city_dir, core_boundary)
    print(f"[pipeline:{config.key}] done -> {city_dir / 'map.html'}")
