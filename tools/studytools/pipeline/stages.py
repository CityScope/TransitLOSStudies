"""The pipeline stages and the study entry points."""
from __future__ import annotations

import gc
import os
import shutil
from pathlib import Path
from typing import Callable, Optional, Union
import geopandas as gpd
import pandas as pd
import polars as pl
import shapely
from transitlos.access.level_of_service import compute_level_of_service
from transitlos.access.street_network import prepare_street_network
from UrbanAccessAnalyzer.api import AreaOfInterest
from ..config import CityConfig
from ..city_core import resolve_core_boundary
from ..figures import percent_area_bar
from ..h3_population import population_and_access_to_h3
from ..params import StudyParams, apply_memory_dial
from transitlos.access.level_of_service import discretize_score

from .areas import (
    _add_area_flags,
    _area_masks,
    _inject_area_outlines,
    _inject_core_outline,
    _load_aoi_gdf,
    _load_area_unions,
    _stats_by_area,
)
from .base import (
    MAP_CENSUS_LEVELS,
    US_HOUSING_KEEP_COLUMNS,
    US_RELIGION_KEEP_COLUMNS,
    _h3_cell_centroids,
    _schema_columns,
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
)
from .column_names import (
    CENSUS_WORLDPOP_GAPFILL_POPULATION_COLUMN,
    WORLDPOP_ONLY_POPULATION_CITIES,
    _register_relative_fields,
    _register_schema_rates,
    _rename_canonical_columns,
    _sanitize_census_columns,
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
    GBA_POPULATION_COLUMN,
    _add_gba_columns,
    _add_gba_vs_census,
    _gba_cache_root,
    _gba_cell_population,
)
from .h3_grid import (
    _add_h3_columns_polars,
    _add_h3_grid,
    _concat_gdf_parquets,
    _tile_worker_cap,
    build_h3_by_resolution,
    build_h3_by_resolution_chunked,
)
from .join_support import (
    _gtfs_dirs,
    _remember_skip,
    _set_floor_area,
    _stops_with_stop_table,
)
from .loaders_europe import (
    ANDORRA_KEEP_COLUMNS,
    CANADA_KEEP_COLUMNS,
    CHILE_CASEN_KEEP_COLUMNS,
    CHILE_KEEP_COLUMNS,
    CHILE_MANZANA_KEEP_COLUMNS,
    GERMANY_BA_PENDLER_KEEP_COLUMNS,
    GERMANY_KEEP_COLUMNS,
    MID_HAMBURG_KEEP_COLUMNS,
    TORONTO_PROFILE_KEEP_COLUMNS,
)
from .loaders_spain import (
    DONOSTIA_PMUS_KEEP_COLUMNS,
    EM_CAPV_KEEP_COLUMNS,
    EUSKADI_KEEP_COLUMNS,
    EUSTAT_MUNICIPAL_KEEP_COLUMNS,
    SPAIN_KEEP_COLUMNS,
)
from .loaders_us import (
    DHC_KEEP_COLUMNS,
    _join_race,
)
from .loaders_world import (
    IMEPLAN_EOD_KEEP_COLUMNS,
    INEGI_KEEP_COLUMNS,
    ISRAEL_COMMUTE_KEEP_COLUMNS,
    TAIPEI_MODE_USE_KEEP_COLUMNS,
    TAIWAN_KEEP_COLUMNS,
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
    SHARE_COLUMNS,
    _share_column_sources,
    _write_census_metadata_json,
)
from .summary import (
    write_city_summary,
)
from .worldpop import (
    _POP_RASTER,
    _add_worldpop_demographic_layers,
    _add_worldpop_gapfill,
    _filter_cells_touching_country_border,
    _join_worldpop_global_schema,
    _worldpop_year_from_filename,
)


def _resample_resolutions(h3_grid: gpd.GeoDataFrame, city_dir: Path, config: CityConfig, params: StudyParams, census_dir: Path, aoi_gdf: gpd.GeoDataFrame) -> dict:
    """The grid at every map and statistics resolution, with the GBA columns."""
    if getattr(params, "chunked_h3_output", None) is not None:
        # tiles are joined back: the later steps need one frame per resolution
        print(f"[pipeline:{config.key}] resampling every map/stats H3 resolution (chunked, tile_resolution={params.chunked_h3_output})")
        chunk_paths_by_res = build_h3_by_resolution_chunked(
            h3_grid, params, config.uses_census,
            output_dir=str(city_dir / "results" / "metro" / "h3_by_resolution_chunks"),
            worldpop_only_population=config.key in WORLDPOP_ONLY_POPULATION_CITIES,
        )
        h3_by_resolution = {res: _concat_gdf_parquets(paths) for res, paths in chunk_paths_by_res.items()}
    else:
        print(f"[pipeline:{config.key}] resampling every map/stats H3 resolution")
        h3_by_resolution = build_h3_by_resolution(
        h3_grid, params, config.uses_census, worldpop_only_population=config.key in WORLDPOP_ONLY_POPULATION_CITIES
    )
    _add_gba_columns(config, census_dir, aoi_gdf, h3_by_resolution=h3_by_resolution)
    return h3_by_resolution


def _write_vehicle_km(city_dir: Path, config: CityConfig, params: StudyParams, aoi_gdf: gpd.GeoDataFrame, core_boundary: gpd.GeoDataFrame) -> None:
    """Daily vehicle-km of the area and core for the Place-rank tab; a failure only warns."""
    try:  # daily vehicle-km inside the AOI / core, shown on the Place-rank tab (non-fatal if it fails)
        from ..cache import osm_dir, resolve_cache_dir
        from transitlos.transit.area_service import compute_vehicle_km

        _pbf = osm_dir(resolve_cache_dir()) / config.pbf_filename if getattr(config, "track_alignment", False) else None

        _extra = {n: gpd.read_file(city_dir / f) for n, f in (("official", "metro_official.gpkg"), ("municipality", "municipality.gpkg")) if (city_dir / f).is_file()}
        _au = _load_area_unions(city_dir)  # the very areas of the Place-rank tab (its population is summed over them)
        if _au:
            _g = lambda k: gpd.GeoDataFrame(geometry=[_au[k]], crs=4326)  # noqa: E731
            _vkm = compute_vehicle_km(city_dir, _g("metro"), _g("core"), extra={"official": _g("official"), "municipality": _g("municipality")}, stops_per_feed=config.stops_per_feed, day_type=params.analysis_day_type, country=getattr(config, "country", None), pbf=_pbf)
        else:
            _vkm = compute_vehicle_km(city_dir, aoi_gdf, core_boundary, extra=_extra, stops_per_feed=config.stops_per_feed, day_type=params.analysis_day_type, country=getattr(config, "country", None), pbf=_pbf)
        print(f"[pipeline:{config.key}] vehicle-km/day: metro {_vkm['metro']['vehicle_km']:,.0f}"
              + (f", core {_vkm['core']['vehicle_km']:,.0f}" if "core" in _vkm else ""))
    except Exception as exc:  # noqa: BLE001
        print(f"[pipeline:{config.key}] WARNING: vehicle-km not computed: {type(exc).__name__}: {exc}")


def _core_metro_masks(city_dir: Path, h3_grid: gpd.GeoDataFrame, stats_grid: gpd.GeoDataFrame, core_union: shapely.Geometry) -> tuple:
    """Core, statistics-core and metro masks of the cells, and the analysis-area unions."""
    core_mask = pd.Series(
        shapely.within(_h3_cell_centroids(h3_grid["h3_cell"]), core_union), index=h3_grid.index
    )
    stats_core_mask = pd.Series(
        shapely.within(_h3_cell_centroids(stats_grid["h3_cell"]), core_union), index=stats_grid.index
    )
    area_unions = _load_area_unions(city_dir)
    if area_unions:   # four analysis areas: `metro` is the UN functional urban area, `core` the UN urban centre
        core_mask = pd.Series(_area_masks(h3_grid["h3_cell"], {"core": area_unions["core"]})["core"], index=h3_grid.index)
        summary_metro_mask = pd.Series(_area_masks(h3_grid["h3_cell"], {"metro": area_unions["metro"]})["metro"], index=h3_grid.index)
    else:
        summary_metro_mask = pd.Series(True, index=h3_grid.index)
    return core_mask, stats_core_mask, summary_metro_mask, area_unions


def _write_stats(city_dir: Path, config: CityConfig, params: StudyParams, h3_grid: gpd.GeoDataFrame, area_unions: dict, core_mask: pd.Series,
                 summary_metro_mask: pd.Series, _lap: Callable[[str], None]) -> None:
    """Equity figure, `h3_grid.parquet` files and `summary.json`."""
    shares = h3_grid["equity_flag"].value_counts(normalize=True, dropna=True).to_dict()
    percent_area_bar(
        {k: v for k, v in shares.items() if k}, f"{config.display_name}: equity flag area share",
        str(city_dir / "figures" / "equity_area_share.jpg"),
    )

    if area_unions:
        # one grid for the whole processing area (the union of the four areas) with a 0/1 membership column per area; not one copy per area
        (city_dir / "results" / "metro").mkdir(parents=True, exist_ok=True)
        _add_area_flags(h3_grid, area_unions).drop(columns="area_m2", errors="ignore").to_parquet(city_dir / "results" / "metro" / "h3_grid.parquet")
        for _old in ("official", "municipality", "core"):
            shutil.rmtree(city_dir / "results" / _old, ignore_errors=True)
    else:
        h3_grid.drop(columns="area_m2", errors="ignore").to_parquet(city_dir / "results" / "metro" / "h3_grid.parquet")
        h3_grid[core_mask].drop(columns="area_m2", errors="ignore").to_parquet(city_dir / "results" / "core" / "h3_grid.parquet")

    # also one GeoParquet per tile, for later stages that read lazily
    if getattr(params, "chunked_h3_output", None) is not None:
        from geohierarchy.chunked_h3_grid import build_h3_grid_chunked

        print(
            f"[pipeline:{config.key}] writing chunked h3 grid "
            f"(tile_resolution={params.chunked_h3_output})"
        )
        chunk_paths = build_h3_grid_chunked(
            pl.from_pandas(pd.DataFrame(h3_grid.drop(columns=["geometry", "area_m2"], errors="ignore"))).with_columns(
                pl.Series("h3_cell", h3_grid["h3_cell"].to_numpy())
            ),
            str(city_dir / "results" / "metro" / "h3_grid_chunks"),
            tile_resolution=params.chunked_h3_output,
        )
        print(f"[pipeline:{config.key}] wrote {len(chunk_paths)} h3 grid chunk files")
        _lap("chunked h3 grid output")

    write_city_summary(
        city_dir,
        config.display_name,
        metro_access=h3_grid.loc[summary_metro_mask, "level_of_service"].to_numpy(),
        metro_population=h3_grid.loc[summary_metro_mask, "population"].to_numpy(),
        core_access=h3_grid.loc[core_mask, "level_of_service"].to_numpy(),
        core_population=h3_grid.loc[core_mask, "population"].to_numpy(),
        metro_grid=h3_grid.loc[summary_metro_mask],
        core_grid=h3_grid.loc[core_mask],
    )
    _lap("stats: regressions/ANOVAs + summary + h3 grid export")


def _census_layers(city_dir: Path, config: CityConfig, params: StudyParams, census_dir: Path, aoi_gdf: gpd.GeoDataFrame, h3_grid: gpd.GeoDataFrame,
                   _lap: Callable[[str], None]) -> Optional[dict]:
    """Score on the census geometries, written to `results/census/`; None without census."""
    census_by_level = None
    if config.uses_census:
        print(f"[pipeline:{config.key}] aggregating level_of_service onto census geometries for the map")
        census_by_level = _census_geometries_with_score(
            h3_grid, aoi_gdf, config.census_states, MAP_CENSUS_LEVELS, census_dir,
            country=config.country, census_module=config.census_module,
            chunk_h3_resolution=params.isochrone_chunk_h3_resolution,
            worldpop_only_population=config.key in WORLDPOP_ONLY_POPULATION_CITIES,
        )
        _add_gba_columns(config, census_dir, aoi_gdf, census_by_level=census_by_level, h3_grid=h3_grid)
        _lap("map: census geometries + score aggregation")

        census_out_dir = city_dir / "results" / "census"
        census_out_dir.mkdir(parents=True, exist_ok=True)
        for level, level_gdf in census_by_level.items():
            level_gdf.to_parquet(census_out_dir / f"{level}.parquet")
        _lap("results: per-census-level parquet export")
        # free the per-level frames
        gc.collect()
    return census_by_level


def _fix_result_columns(city_dir: Path, config: CityConfig, h3_by_resolution: dict, census_by_level: Optional[dict]) -> None:
    """Built-surface, WorldPop and part columns of the downloads, in place."""
    for _frames in (h3_by_resolution, census_by_level or {}):   # the built-surface vs census columns in the downloads too
        for _k in list(_frames):
            _frames[_k] = _add_gba_vs_census(_frames[_k])
    if not config.worldpop_layers:   # an area with its own census: no WorldPop columns in the results
        for _frames in (h3_by_resolution, census_by_level or {}):
            for _k in list(_frames):
                _frames[_k] = _frames[_k].drop(columns=[c for c in _frames[_k].columns if str(c).startswith("worldpop_")])
    _fix_part_columns(city_dir, h3_by_resolution, census_by_level)


def _write_map(city_dir: Path, config: CityConfig, params: StudyParams, h3_by_resolution: dict, census_by_level: Optional[dict], stats_grid: gpd.GeoDataFrame,
               stats_core_mask: pd.Series, stops: gpd.GeoDataFrame, access_gdf: gpd.GeoDataFrame, development_gdf: object, map_routes_gdf: gpd.GeoDataFrame,
               downloads_manifest: dict, tile_workers: Optional[int], _lap: Callable[[str], None]) -> None:
    """Write `map.html`, tiles and the census metadata."""
    from transitlos.map import build_city_map

    stats_grid = filter_map_columns(city_dir, h3_by_resolution, census_by_level, stats_grid)
    _register_relative_fields(city_dir)
    from transitlos.scenarios import goals as _goals
    _goals.set_goals(getattr(config, "goals", None))   # the study's own goals, else the defaults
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
            development_gdf=_map_dev,
            include_streets=not getattr(config, "map_finest_only", False),
            include_development=not getattr(config, "map_finest_only", False),
            renderer=os.environ.get("TRANSITLOS_RENDERER", "maplibre"),
            downloads_manifest=downloads_manifest,
            share_source_map=_share_column_sources(stats_grid),
            country=config.country,
        )
    _write_census_metadata_json(city_dir, stats_grid, h3_by_resolution, census_by_level, config.country, _share_column_sources(stats_grid))
    _lap("map: build_city_map (tile generation + HTML, incl. development overlay)")


def _finish_map_extras(city_dir: Path, config: CityConfig, run_stats: bool, core_boundary: gpd.GeoDataFrame, _lap: Callable[[str], None]) -> None:
    """Population chunks of the map editor and the area outlines."""
    print(f"[pipeline:{config.key}] building H3 res-11 population chunks for the map editor")
    try:
        from transitlos.map.pop_chunks import build_population_chunks_from_parquet

        pop_chunks_summary = build_population_chunks_from_parquet(
            str(city_dir / "results" / "metro" / "h3_grid.parquet") if run_stats
            else str(city_dir / "results" / "metro" / "h3_grid.parquet"),
            str(city_dir / "pop_chunks"),
        )
        print(f"[pipeline:{config.key}]  -> {pop_chunks_summary}")
    except Exception as exc:  # pragma: no cover - never let this abort an otherwise-finished run
        print(f"[pipeline:{config.key}] WARNING: population chunk generation failed: {exc}")
    _lap("map: population chunks for editor")
    if _load_area_unions(city_dir):
        _inject_area_outlines(city_dir)
    else:
        _inject_core_outline(city_dir, core_boundary)


def _finish_pipeline_stages(
    city_dir: Path,
    config: CityConfig,
    params: StudyParams,
    census_dir: Path,
    aoi_gdf: gpd.GeoDataFrame,
    h3_grid: gpd.GeoDataFrame,
    stops: gpd.GeoDataFrame,
    access_gdf: Union[gpd.GeoDataFrame, Path],
    tile_workers: Optional[int] = 4,
    run_stats: bool = True,
    _lap: Callable[[str], None] = lambda label: None,
    build_map: bool = True,
) -> None:
    """Common end of a full run and a census refresh: resample, core/metro split, statistics, downloads, map.

    Args:
        city_dir: Folder of the city.
        config: Area configuration.
        params: Pipeline parameters.
        census_dir: Census cache folder.
        aoi_gdf: Area of interest.
        h3_grid: Native grid with population, access and census columns.
        stops: Scored stops.
        access_gdf: Edges with level of service, or the parquet path.
        tile_workers: Parallel tile workers.
        run_stats: Write the statistics and grid files.
        _lap: Timing printer.
        build_map: False stops after the downloads.
    """
    if (city_dir / "results" / "landuse_cells.parquet").is_file():   # parks, water, protected land and forest: no more-housing potential there (scoring/build_landuse.py)
        os.environ["PTLOS_LANDUSE_CELLS"] = str(city_dir / "results" / "landuse_cells.parquet")
    h3_grid = _sanitize_census_columns(h3_grid)   # derived shares can still be entirely empty (e.g. a missing denominator source)
    h3_by_resolution = _resample_resolutions(h3_grid, city_dir, config, params, census_dir, aoi_gdf)
    _write_rescale_factors(city_dir)
    h3_grid = h3_by_resolution[params.h3_resolution]
    stats_grid = h3_by_resolution[params.stats_h3_resolution]

    _lap("resample to every h3 resolution")
    print(f"[pipeline:{config.key}] resolving city-core boundary and splitting core/metro")
    core_boundary = resolve_core_boundary(
        config.display_name,
        config.country == "USA",
        state=config.census_states[0] if config.census_states else None,
        geocode_name=config.geocode_name,
        core_file=city_dir / "core.gpkg",
    )
    core_union = core_boundary.union_all()
    _write_vehicle_km(city_dir, config, params, aoi_gdf, core_boundary)
    core_mask, stats_core_mask, summary_metro_mask, area_unions = _core_metro_masks(city_dir, h3_grid, stats_grid, core_union)

    _lap("core/metro boundary split")
    if run_stats:
        _write_stats(city_dir, config, params, h3_grid, area_unions, core_mask, summary_metro_mask, _lap)

    print(f"[pipeline:{config.key}] building map")
    if isinstance(access_gdf, Path):
        access_gdf = gpd.read_parquet(access_gdf)
    census_by_level = _census_layers(city_dir, config, params, census_dir, aoi_gdf, h3_grid, _lap)

    from transitlos.map import build_route_lines


    # every stop_id is drawn at its own location

    stops = _stops_with_stop_table(city_dir, config, stops)
    # the routes download keeps all routes; the map layer hides straight-line ones
    routes_lines_gdf = build_route_lines(_gtfs_dirs(city_dir / "gtfs"), aoi=aoi_gdf, exclude_no_shape_routes=False)
    map_routes_gdf = _map_routes_gdf_for_display(routes_lines_gdf, city_dir)

    _apply_map_field_policy()
    _ensure_worldpop_shares(h3_by_resolution)
    development_gdf = development_gdf_for_map(census_by_level)
    gc.collect()

    _fix_result_columns(city_dir, config, h3_by_resolution, census_by_level)
    downloads_manifest = _export_downloads(
        city_dir, h3_by_resolution, census_by_level, stops, routes_lines_gdf, core_union, core_boundary.crs,
        area_unions=area_unions,
    )
    _lap("results: per-resolution/per-level/stops/routes download parquet export")
    if not build_map:
        print(f"[pipeline:{config.key}] done (no map: build_map=False)")
        return
    # collect before the memory peak of the tile build
    gc.collect()

    _write_map(city_dir, config, params, h3_by_resolution, census_by_level, stats_grid, stats_core_mask, stops, access_gdf, development_gdf,
               map_routes_gdf, downloads_manifest, tile_workers, _lap)
    _finish_map_extras(city_dir, config, run_stats, core_boundary, _lap)
    print(f"[pipeline:{config.key}] done")


def _stops_and_access(city_dir: Path, config: CityConfig, params: StudyParams, aoi: AreaOfInterest, aoi_gdf: gpd.GeoDataFrame, streets_root: Path,
                      date_range: Optional[Union[tuple, dict]], strict_date: bool, resuming: bool, stops_path: Path, access_path: Path,
                      _lap: Callable[[str], None]) -> tuple:
    """Scored stops and street level of service: computed, or loaded (access as its path) when resuming."""
    if resuming:
        print(f"[pipeline:{config.key}] reuse_cached_los: loading cached stops + access edges")
        stops = gpd.read_parquet(stops_path)
        # the edges stay a path: they are read in chunks later
        access_gdf = access_path
        print(f"[pipeline:{config.key}]  -> {len(stops)} stops (scored edges loaded lazily/chunked)")
        _lap("load cached stops + level of service")
    else:
        print(f"[pipeline:{config.key}] preparing street network")
        network = prepare_street_network(
            aoi, cache_dir=str(city_dir / "streets"), pbf_path=str(streets_root / config.pbf_filename),
            cluster_distance=params.street_simplify_distance, connected=config.street_crop_connected,
        )

        _lap("street network")
        print(f"[pipeline:{config.key}] loading + scoring stops")
        # `stops_per_feed` scores each feed on its own date (calendars that do not overlap), see transitlos.scoring.feed_scoring
        from transitlos.scoring.feed_scoring import score_city_stops

        try:
            stops = score_city_stops(
                _gtfs_dirs(city_dir / "gtfs"), aoi_gdf, per_feed=config.stops_per_feed, date_range=date_range, strict_date=strict_date,
                start_time=params.analysis_start_time, end_time=params.analysis_end_time, day_type=params.analysis_day_type,
            )
        except ValueError as e:
            if "no feed produced any scored stop" not in str(e) or not os.environ.get("STUDY_ALLOW_NO_TRANSIT"):
                raise
            # a populated area without any transit stop keeps its cells (level of service 0): no stops, every street edge unserved
            num = ("headway_minutes", "avg_speed_kmh", "min_speed_cutoff_kmh", "mrc_score", "speed_score", "frequency_score", "stop_score", "stop_lat", "stop_lon", "route_type")
            txt = ("parent_station", "route_ids", "scoring_mode", "stop_name", "analysis_date", "source_feed", "mode_category", "route_levels", "authority_levels")
            stops = gpd.GeoDataFrame({**{c: pd.Series(dtype="float64") for c in num}, **{c: pd.Series(dtype="object") for c in txt}}, geometry=gpd.GeoSeries([], crs=4326), crs=4326)
        if (city_dir / "route_attributes.parquet").is_file():   # optional route attributes of the study (e.g. route and authority levels): unique values per stop group
            from transitlos.transit.route_attributes import attach_route_attributes

            stops = gpd.GeoDataFrame(attach_route_attributes(stops, pd.read_parquet(city_dir / "route_attributes.parquet")), geometry="geometry", crs=stops.crs)
        stops.to_parquet(stops_path)

        _lap("stops load + scoring")
        print(f"[pipeline:{config.key}] computing street-level level of service")
        access_gdf = compute_level_of_service(
            aoi, network=network, stops=stops, region=params.region,
            walk_distance_steps=params.walk_distance_steps, score_bins=params.score_bins,
            max_walk_distance_m=params.walk_distance_steps[-1],
            # chunked isochrones only when `isochrone_chunk_h3_resolution` is set
            chunk_h3_resolution=params.isochrone_chunk_h3_resolution,
            chunk_buffer_m=params.isochrone_chunk_buffer_m,
        )
        access_gdf["level_of_service"] = discretize_score(access_gdf["level_of_service"].to_numpy(), params.score_bin_width)
        access_gdf.to_parquet(access_path)
        # free the street network before the H3 join
        del network

        _lap("level of service (isochrones)")

    return stops, access_gdf


def _population_and_access(city_dir: Path, config: CityConfig, params: StudyParams, census_dir: Path, aoi_gdf: gpd.GeoDataFrame,
                           access_gdf: Union[gpd.GeoDataFrame, Path], worldpop_root: Path, _lap: Callable[[str], None]) -> pl.DataFrame:
    """Population and access per cell; checkpointed for areas without census."""
    # without census the result is checkpointed (slow on large areas)
    pop_access_checkpoint_path = city_dir / "results" / "pop_access_h3_checkpoint.parquet"
    _POP_RASTER["path"] = str(worldpop_root / config.worldpop_filename)
    if not config.uses_census and pop_access_checkpoint_path.is_file():
        print(f"[pipeline:{config.key}] loading cached pop_access_h3 checkpoint (skipping edge join + worldpop global-schema join)")
        pop_access_h3 = pl.read_parquet(pop_access_checkpoint_path)
        if getattr(config, "gba_buildings", False):   # the built-surface estimate is cheap: always recomputed (the checkpoint may hold an older rule)
            pop_access_h3 = pop_access_h3.with_columns(pl.Series(GBA_POPULATION_COLUMN, _gba_cell_population(
                config, city_dir, aoi_gdf, census_dir, pop_access_h3["h3_cell"].to_list(), params.h3_resolution,
                worldpop=pop_access_h3["population"].to_numpy() if "population" in pop_access_h3.columns else None)))
        _lap("worldpop -> h3 + street access join + worldpop global-schema join (from checkpoint)")
    else:
        print(f"[pipeline:{config.key}] resampling WorldPop to H3 + assigning level_of_service (distance-based touching)")
        # every cell within `h3_street_max_dist_m` of a street, whatever its population
        pop_access_h3 = population_and_access_to_h3(
            str(worldpop_root / config.worldpop_filename), aoi_gdf, access_gdf, resolution=params.h3_resolution,
            street_max_dist_m=params.h3_street_max_dist_m,
        )
        if getattr(config, "gba_buildings", False):   # built-surface population on the street cells (census rate x cell built area)
            pop_access_h3 = pop_access_h3.with_columns(pl.Series(GBA_POPULATION_COLUMN, _gba_cell_population(
                config, city_dir, aoi_gdf, census_dir, pop_access_h3["h3_cell"].to_list(), params.h3_resolution,
                worldpop=pop_access_h3["population"].to_numpy() if "population" in pop_access_h3.columns else None)))

        _lap("worldpop -> h3 + street access join")
        if not config.uses_census:
            print(
                f"[pipeline:{config.key}] no census support for country={config.country!r} -- "
                "joining WorldPop global-schema layers instead (see _join_worldpop_global_schema)"
            )
            pop_access_h3 = _join_worldpop_global_schema(
                pop_access_h3,
                aoi_gdf,
                params.h3_resolution,
                _worldpop_year_from_filename(config.worldpop_filename),
                city_dir / "worldpop_global_schema",
            )
            _lap("worldpop global-schema join")
            pop_access_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            pop_access_h3.write_parquet(pop_access_checkpoint_path)
            print(f"[pipeline:{config.key}] wrote pop_access_h3 checkpoint -> {pop_access_checkpoint_path}")

    return pop_access_h3


def _join_all_census(city_dir: Path, config: CityConfig, params: StudyParams, census_dir: Path, aoi_gdf: gpd.GeoDataFrame, pop_access_h3: pl.DataFrame,
                     _lap: Callable[[str], None]) -> gpd.GeoDataFrame:
    """The grid with census, race and workplaces columns, pruned, border-clipped and gap-filled."""
    h3_grid = _add_h3_grid(pop_access_h3)
    # built floor area per native cell (cadaster, GBA where none): the census counts are spread by it (`_join_polygon_stats`)
    _remember_skip(config)
    _set_floor_area(config, aoi_gdf, params.h3_resolution, _gba_cache_root(census_dir))
    _lap("building floor areas")
    print(f"[pipeline:{config.key}] joining census attributes for country={config.country!r} ({len(params.census_levels)} levels)")
    # never chunked: a polygon across chunks would be counted once per chunk
    h3_grid = _join_polygon_stats_lightweight(
        _join_census,
        h3_grid,
        aoi_gdf,
        config.census_states,
        params.census_levels,
        census_dir,
        country=config.country,
        census_module=config.census_module,
        skip=config.census_skip,
    )
    _lap("census ACS join")
    print(f"[pipeline:{config.key}] joining decennial race/ethnicity attributes")
    if "dhc" not in config.census_skip:
        h3_grid = _join_polygon_stats_lightweight(_join_race, h3_grid, aoi_gdf, config.census_states, census_dir, country=config.country)
    _lap("census DHC race join")
    print(f"[pipeline:{config.key}] joining LODES WAC workplaces counts")
    try:
        if "lodes" in config.census_skip:
            raise RuntimeError("skipped (not chosen)")
        h3_grid = _join_polygon_stats_lightweight(_join_jobs, h3_grid, aoi_gdf, config.census_states, census_dir, country=config.country)
    except Exception as exc:  # pragma: no cover - LODES availability varies by state/year
        print(f"[pipeline] skipping LODES workplaces join: {exc}")
    _lap("LODES workplaces join")
    # canonical names, now that every source is joined
    h3_grid = _rename_canonical_columns(h3_grid)
    h3_grid = _prune_cells_without_people(h3_grid, config)
    _lap("canonical column rename")

    if config.exclude_cells_touching_country_border:
        h3_grid = _filter_cells_touching_country_border(
            h3_grid, config.border_country_geocode_name, city_dir / "border_clip"
        )
        _lap("border clip")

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
        _lap("worldpop census gap-fill")
    return h3_grid


def _join_demographics(city_dir: Path, config: CityConfig, params: StudyParams, aoi_gdf: gpd.GeoDataFrame, h3_grid: gpd.GeoDataFrame,
                       _lap: Callable[[str], None]) -> gpd.GeoDataFrame:
    """The grid with the `worldpop_` demographic layers."""
    # WorldPop layers for census areas (the others already have them)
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
        _lap("worldpop demographic layers")

    return h3_grid


def run_city_study(
    city_dir: Path,
    config: CityConfig,
    params: StudyParams,
    streets_root: Path,
    worldpop_root: Path,
    census_root: Optional[Path] = None,
    date_range: Optional[Union[tuple, dict]] = None,
    strict_date: bool = False,
    reuse_cached_los: bool = False,
    tile_workers: Optional[int] = 4,
    build_map: bool = True,
) -> None:
    """Run the whole pipeline of one area: stops, level of service, H3 population, census, statistics, map.

    `STUDY_CHUNK_H3_RES` (3..6) and `STUDY_CHUNK_BUFFER_M` make the chunked stages use smaller pieces (less memory).

    Args:
        city_dir: City folder with `aoi.gpkg` and `gtfs/`; receives `streets/`, `results/`, `figures/`, `map.html`.
        config: Area configuration.
        params: Pipeline parameters.
        streets_root: Folder of the `.osm.pbf` extracts.
        worldpop_root: Folder of the WorldPop rasters.
        census_root: Census cache folder; default `<city_dir>/uscensus`.
        date_range: `(start, end)` for the GTFS, or `{feed folder: (start, end)}` with `stops_per_feed`.
        strict_date: Use the given date as is.
        reuse_cached_los: Resume from `results/stops.parquet` and `access_edges.parquet`; only if nothing
            behind the level of service changed.
        tile_workers: Tile processes; forked copies of this process, so memory grows with them. None = all CPUs.
        build_map: False stops after `results/downloads/`.
    """
    params = apply_memory_dial(params)
    if os.environ.get("STUDY_CHUNK_H3_RES"):
        print(f"[pipeline] memory dial: chunks of H3 res {params.isochrone_chunk_h3_resolution}, buffer {params.isochrone_chunk_buffer_m:.0f} m", flush=True)
    _set_bare_source_file(city_dir)
    import time as _time
    _t0 = [_time.time()]

    def _lap(label: str) -> None:
        """Print the time since the last step."""
        now = _time.time()
        print(f"[pipeline:{config.key}][TIMING] {label}: {now - _t0[0]:.1f}s")
        _t0[0] = now

    city_dir = Path(city_dir)
    census_dir = Path(census_root) if census_root is not None else city_dir / "uscensus"
    for sub in ("streets", "results", "figures"):
        (city_dir / sub).mkdir(parents=True, exist_ok=True)
    census_dir.mkdir(parents=True, exist_ok=True)
    (city_dir / "results" / "core").mkdir(parents=True, exist_ok=True)
    (city_dir / "results" / "metro").mkdir(parents=True, exist_ok=True)

    aoi_gdf = _load_aoi_gdf(city_dir, config)
    aoi = AreaOfInterest(aoi_gdf)

    stops_path = city_dir / "results" / "stops.parquet"
    access_path = city_dir / "results" / "access_edges.parquet"
    resuming = reuse_cached_los and stops_path.is_file() and access_path.is_file()

    stops, access_gdf = _stops_and_access(city_dir, config, params, aoi, aoi_gdf, streets_root, date_range, strict_date, resuming,
                                          stops_path, access_path, _lap)

    pop_access_h3 = _population_and_access(city_dir, config, params, census_dir, aoi_gdf, access_gdf, worldpop_root, _lap)

    # `population` is WorldPop until `_finalize_population_columns` runs after resampling
    if config.uses_census:
        h3_grid = _join_all_census(city_dir, config, params, census_dir, aoi_gdf, pop_access_h3, _lap)
    else:
        # polars without geometry: `build_h3_by_resolution` builds it last, to save memory
        h3_grid = _add_h3_columns_polars(pop_access_h3)

    if config.uses_census:
        h3_grid = _join_demographics(city_dir, config, params, aoi_gdf, h3_grid, _lap)

    _finish_pipeline_stages(
        city_dir, config, params, census_dir, aoi_gdf, h3_grid, stops, access_gdf,
        tile_workers=tile_workers, run_stats=True, _lap=_lap, build_map=build_map,
    )


# the KEEP sets also take every feature of their pycensus schema, updated in place
for _keep, _args in (
    (DHC_KEEP_COLUMNS, ("usa", "dhc", "dhc_")),
    (INEGI_KEEP_COLUMNS, ("mexico", "inegi", "inegi_")),
    (EUSKADI_KEEP_COLUMNS, ("euskadi", "eustat", "eustat_")),
    (EUSTAT_MUNICIPAL_KEEP_COLUMNS, ("euskadi", "eustat", "eustat_")),
    (EUSTAT_MUNICIPAL_KEEP_COLUMNS, ("euskadi", "eustat_municipal", "eustat_")),
    (SPAIN_KEEP_COLUMNS, ("spain", "censo2021", "censo2021_")),
    (SPAIN_KEEP_COLUMNS, ("spain", "ine", "ine_")),
    (SPAIN_KEEP_COLUMNS, ("spain", "adrh", "ine_")),
    (CANADA_KEEP_COLUMNS, ("canada", "statcan", "statcan_")),
    (ANDORRA_KEEP_COLUMNS, ("andorra", "estadisticaad", "estadisticaad_")),
    (TAIWAN_KEEP_COLUMNS, ("taiwan", "moi", "moi_")),
    (CHILE_KEEP_COLUMNS, ("chile", "ine", "ine_cl_")),
    (CHILE_CASEN_KEEP_COLUMNS, ("chile", "casen", "casen_cl_")),
    (ISRAEL_COMMUTE_KEEP_COLUMNS, ("israel", "cbs_commute", "cbscommute_")),
    (IMEPLAN_EOD_KEEP_COLUMNS, ("mexico", "imeplan_eod", "imepeod_")),
    (DONOSTIA_PMUS_KEEP_COLUMNS, ("spain", "donostia_pmus", "donpmus_")),
    (TAIPEI_MODE_USE_KEEP_COLUMNS, ("taiwan", "taipei_mode_use", "tpemode_")),
    (MID_HAMBURG_KEEP_COLUMNS, ("germany", "mid_hamburg", "midhh_")),
    (EM_CAPV_KEEP_COLUMNS, ("spain", "em_capv", "emcapv_")),
    (GERMANY_KEEP_COLUMNS, ("germany", "destatis", "destatis_")),
    (GERMANY_BA_PENDLER_KEEP_COLUMNS, ("germany", "ba_pendler", "ba_pendler_")),
    (TORONTO_PROFILE_KEEP_COLUMNS, ("canada", "toronto", "statcan_")),
    (US_RELIGION_KEEP_COLUMNS, ("usa", "religion", "usrc_")),
    (US_HOUSING_KEEP_COLUMNS, ("usa", "housing", "ushs_")),
    (CHILE_MANZANA_KEEP_COLUMNS, ("chile", "ine_manzana", "ine_cl_")),
):
    _keep.update(_schema_columns(*_args))
    _register_schema_rates(*_args)


# `cbs_population` is renamed on finalizing: the CBS shares fall back to the new names
for _share, _cands in SHARE_COLUMNS.items():
    if _share.startswith("cbs_") and _cands and _cands[0][1] == "cbs_population":
        _cands.extend([(_cands[0][0], "census_residents"), (_cands[0][0], "population")])
