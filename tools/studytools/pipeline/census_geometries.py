"""Census polygons with their level of service, for the map."""
from __future__ import annotations

import re
import time as _time
from pathlib import Path
from typing import Callable, Optional
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from geohierarchy import GeoHierarchy
from geohierarchy.aggregation import Mean, Sum
from transitlos.stats.potential import (
    equity_flag,
)

from geohierarchy.utils import sjoin_nearest_chunked
from .base import (
    LODES_KEEP_COLUMNS,
    _CENSUS_SKIP,
    _LAST_LEVEL_SOURCES,
    _built_fractions,
    _census_population_column,
    _h3_cell_centroids,
    _restore_population_prefix,
)
from .census_join import (
    _census_loader_and_levels_for_map,
    _census_polygon_agg_chunked,
)
from .column_names import (
    _population_column,
    _rename_canonical_columns,
    development_density_column,
)
from .gba import (
    GBA_VS_CENSUS_COLUMNS,
    _add_gba_vs_census,
)
from .h3_resample import (
    _resample_missing_h3_counts,
)
from .loaders_europe import (
    GERMANY_BA_KEEP_COLUMNS,
    GERMANY_BA_PENDLER_KEEP_COLUMNS,
)
from .loaders_us import (
    DHC_KEEP_COLUMNS,
)
from .map_fields import (
    _order_map_fields,
)
from .population import (
    _add_derived_density_columns,
    _add_pop_workplaces_columns,
    _finalize_population_columns,
    filter_populated,
)
from .shares import (
    _add_share_columns,
)
from .worldpop import (
    _add_worldpop_outside_census_columns,
)


def _clip_level_to_aoi(census_gdf: gpd.GeoDataFrame, aoi: gpd.GeoDataFrame) -> tuple:
    """Clip one level's polygons to the AOI; returns (census_gdf, raw geometry, unclipped geometry, AOI union)."""
    # Clip to the padded AOI bbox first: huge polygons make simplify and point tests too slow.
    census_gdf["_raw_pos"] = np.arange(len(census_gdf))
    _raw_geom = gpd.GeoSeries(census_gdf.geometry.to_numpy(), index=census_gdf["_raw_pos"].to_numpy(), crs=census_gdf.crs)
    _minx, _miny, _maxx, _maxy = aoi.to_crs(census_gdf.crs).total_bounds
    _pad = 0.05
    census_gdf["geometry"] = census_gdf.geometry.clip_by_rect(
        _minx - _pad, _miny - _pad, _maxx + _pad, _maxy + _pad
    )
    census_gdf = census_gdf[~census_gdf.geometry.is_empty].reset_index(drop=True)
    census_gdf["_geo_idx"] = census_gdf.index
    census_gdf["geometry"] = census_gdf.geometry.simplify(0.00003, preserve_topology=True)
    # Then intersect with the AOI. `_orig_area_m2` is the unit's true area, to scale counts later.
    census_gdf["_orig_area_m2"] = gpd.GeoSeries(_raw_geom.reindex(census_gdf["_raw_pos"].to_numpy()).to_numpy(), crs=census_gdf.crs).to_crs(census_gdf.estimate_utm_crs()).area.to_numpy()
    census_gdf["_orig_pos"] = np.arange(len(census_gdf))  # stable unit id
    _full_geom = gpd.GeoSeries(census_gdf.geometry.to_numpy(), index=census_gdf["_orig_pos"].to_numpy(), crs=census_gdf.crs)  # before the AOI clip
    _aoi_union = shapely.make_valid(aoi.to_crs(census_gdf.crs).geometry.union_all())
    try:
        census_gdf["geometry"] = census_gdf.geometry.intersection(_aoi_union)
    except shapely.errors.GEOSException:  # self-touching polygon: repair and clip again
        census_gdf["geometry"] = census_gdf.geometry.buffer(0).intersection(_aoi_union)
    # Keep polygonal parts only: `gpd.overlay` rejects lines and collections.
    def _polygonal(g: shapely.Geometry) -> shapely.Geometry:
        """Polygonal part of a geometry."""
        if g is None or g.is_empty or g.geom_type in ("Polygon", "MultiPolygon"):
            return g
        parts = [q for q in getattr(g, "geoms", []) if q.geom_type in ("Polygon", "MultiPolygon")]
        return shapely.union_all(parts) if parts else g
    census_gdf["geometry"] = census_gdf.geometry.apply(_polygonal)
    census_gdf = census_gdf[census_gdf.geom_type.isin(("Polygon", "MultiPolygon"))]
    census_gdf = census_gdf[~census_gdf.geometry.is_empty].reset_index(drop=True)
    census_gdf["_geo_idx"] = census_gdf.index

    return census_gdf, _raw_geom, _full_geom, _aoi_union


def _aggregate_cells_on_level(
    h3_grid: gpd.GeoDataFrame, census_gdf: gpd.GeoDataFrame, level: str, chunk_h3_resolution: Optional[int]
) -> tuple:
    """Population-weighted LOS and area-weighted population of the cells on each polygon.

    Args:
        h3_grid: Cells with `h3_cell`, `population`, `level_of_service`.
        census_gdf: The level's polygons with `_geo_idx`.
        level: Level name, for the timing log.
        chunk_h3_resolution: H3 resolution of the processing chunks, None for one pass.

    Returns:
        (`_geo_idx`, `level_of_service`, `_h3_fallback_population` table, populated cell mask).
    """
    # Join hexagons, not centres: a block of one hexagon size may hold no centre.
    # Cells without population add nothing and are left out.
    populated_mask = h3_grid["population"].to_numpy(dtype=float) > 0
    pts = gpd.GeoDataFrame(
        {
            # Series keep the h3 index, so columns and geometry stay aligned.
            "level_of_service": h3_grid.loc[populated_mask, "level_of_service"],
            "population": h3_grid.loc[populated_mask, "population"],
        },
        geometry=h3_grid.loc[populated_mask].geometry,
        crs=h3_grid.crs,
    ).to_crs(census_gdf.crs)
    # Population-weighted mean LOS and population sum; unmatched polygons stay null. Exact overlap weights are too slow for LOS.
    if chunk_h3_resolution is not None:
        # Chunked: same result, bounded memory.
        _t1 = _time.time()
        agg_result = _census_polygon_agg_chunked(
            pts, h3_grid.loc[populated_mask, "h3_cell"], census_gdf, chunk_h3_resolution
        )
        print(f"[TIMING] {level}: chunked add_vector_data (level_of_service + population) took {_time.time()-_t1:.1f}s, pts rows={len(pts)}")
    else:
        _t1 = _time.time()
        hierarchy = GeoHierarchy(crs=census_gdf.crs)
        hierarchy.add_level(
            "_census_map_level", census_gdf[["_geo_idx", "geometry"]].copy(), id_col="_geo_idx"
        )
        print(f"[TIMING] {level}: add_level took {_time.time()-_t1:.1f}s")
        _t2 = _time.time()
        hierarchy.add_vector_data(
            pts,
            level="_census_map_level",
            columns=["level_of_service"],
            agg={
                "level_of_service": Mean(weight_column="population", geoweighted=False),
            },
            fill_null=None,
            # `intersects`: by centroid, small blocks would lose straddling hexagons.
            intersection_mode="intersects",
        )
        print(f"[TIMING] {level}: add_vector_data (level_of_service) took {_time.time()-_t2:.1f}s, pts rows={len(pts)}")
        # Population is split by overlap area.
        _t3 = _time.time()
        hierarchy.add_vector_data(
            pts,
            level="_census_map_level",
            columns=["population"],
            agg={"population": Sum(geoweighted=True)},
            fill_null=None,
            intersection_mode="exact",
        )
        print(f"[TIMING] {level}: add_vector_data (population, area-weighted) took {_time.time()-_t3:.1f}s")
        _hier_id_col = hierarchy.id_cols["_census_map_level"]
        agg_result = hierarchy["_census_map_level"][[_hier_id_col, "level_of_service", "population"]]
        agg_result = agg_result.rename(
            columns={_hier_id_col: "_geo_idx", "population": "_h3_fallback_population"}
        )
    return agg_result, populated_mask


def _fill_level_from_cells(
    census_gdf: gpd.GeoDataFrame, agg_result: pd.DataFrame, h3_grid: gpd.GeoDataFrame, centroids: pd.Series
) -> gpd.GeoDataFrame:
    """Merge the cell aggregates, fill gaps from the nearest cell and set area, population and density.

    Args:
        census_gdf: The level's clipped polygons with `_geo_idx`.
        agg_result: Output of `_aggregate_cells_on_level`.
        h3_grid: Cells with `level_of_service` and `population`.
        centroids: Cell centre points, indexed as `h3_grid`.

    Returns:
        Polygons with `level_of_service`, `area_m2`, population and `pop_density` (people/km2).
    """
    grouped_index = agg_result.loc[agg_result["level_of_service"].notna(), "_geo_idx"]

    census_gdf = census_gdf.merge(agg_result, on="_geo_idx", how="left")
    # Gaps take the cell population; polygons without cells take the nearest cell.
    unmatched = census_gdf.loc[~census_gdf["_geo_idx"].isin(grouped_index)]
    if not unmatched.empty:
        # `sjoin_nearest` needs a metric CRS.
        utm_crs = census_gdf.estimate_utm_crs()
        unmatched_pts = gpd.GeoDataFrame(
            {"_geo_idx": unmatched["_geo_idx"].to_numpy()},
            geometry=unmatched.geometry.representative_point(),
            crs=census_gdf.crs,
        ).to_crs(utm_crs)
        # Nearest by cell centre.
        centroid_pts_utm = gpd.GeoDataFrame(
            {"level_of_service": h3_grid["level_of_service"], "population": h3_grid["population"]},
            geometry=centroids,
            crs=h3_grid.crs,
        ).to_crs(utm_crs)
        nearest = sjoin_nearest_chunked(unmatched_pts, centroid_pts_utm, id_col="_geo_idx")
        nearest = nearest.drop_duplicates(subset="_geo_idx").set_index("_geo_idx")
        census_gdf = census_gdf.merge(
            nearest[["level_of_service", "population"]].rename(
                columns={"level_of_service": "_nearest_level_of_service", "population": "_nearest_population"}
            ),
            left_on="_geo_idx",
            right_index=True,
            how="left",
        )
        census_gdf["level_of_service"] = census_gdf["level_of_service"].fillna(census_gdf["_nearest_level_of_service"])
        # Same fallback for population.
        census_gdf["_h3_fallback_population"] = census_gdf["_h3_fallback_population"].fillna(
            census_gdf["_nearest_population"]
        )
        census_gdf = census_gdf.drop(columns=["_nearest_level_of_service", "_nearest_population"])
    # No access information means 0, not null.
    census_gdf["level_of_service"] = census_gdf["level_of_service"].fillna(0.0)
    census_gdf["area_m2"] = census_gdf.to_crs(census_gdf.estimate_utm_crs()).geometry.area
    # Fill the population column from the cells so none is null.
    pop_col_for_fill = _population_column(census_gdf)
    if pop_col_for_fill is None:
        census_gdf["population"] = census_gdf["_h3_fallback_population"]
    else:
        census_gdf[pop_col_for_fill] = census_gdf[pop_col_for_fill].fillna(
            census_gdf["_h3_fallback_population"]
        )
    # Kept apart from `population`, which would take priority over the census count.
    census_gdf["worldpop_population_map_source"] = census_gdf["_h3_fallback_population"]
    census_gdf = census_gdf.drop(columns=["_h3_fallback_population"])
    # People per km2, as the H3 grids.
    pop_col_for_density = _population_column(census_gdf)
    census_gdf["pop_density"] = (
        census_gdf[pop_col_for_density] if pop_col_for_density else np.nan
    ) / (census_gdf["area_m2"] / 1e6)
    return census_gdf


def _merge_level_workplaces(
    census_gdf: gpd.GeoDataFrame, aoi: gpd.GeoDataFrame, states_arg: Optional[list], level: str, cache_dir: Path, country: str
) -> gpd.GeoDataFrame:
    """Merge the level's workplaces (USA, Germany) and German commuter figures by GEOID.

    Args:
        census_gdf: The level's polygons.
        aoi: Study area.
        states_arg: Regions for the loaders, or None.
        level: Census level.
        cache_dir: Loader cache folder.
        country: ISO3 code.

    Returns:
        `census_gdf` with the columns added; unchanged where a source fails.
    """
    try:
        if (country == "USA" and "lodes" in _CENSUS_SKIP) or (country == "DEU" and "ba_workplaces" in _CENSUS_SKIP):
            raise RuntimeError("left out (not chosen)")
        if country == "USA":
            from pycensus.economy.employment.regions.usa import lodes_wac as lodes

            workplaces_gdf = lodes.load_wac(
                aoi=aoi, states=states_arg, level=level, cache_dir=str(cache_dir)
            )
            workplaces_keep_columns = LODES_KEEP_COLUMNS
        elif country == "DEU":
            from pycensus.economy.employment.regions.germany import ba

            workplaces_gdf = ba.load(aoi=aoi, regions=states_arg, level=level, cache_dir=str(cache_dir))
            workplaces_keep_columns = GERMANY_BA_KEEP_COLUMNS
        else:
            raise ValueError(f"no LODES-equivalent workplaces source for country={country!r}")
        census_gdf = census_gdf.merge(
            workplaces_gdf[["GEOID", *sorted(workplaces_keep_columns)]], on="GEOID", how="left"
        )
    except Exception as exc:  # pragma: no cover - level/state availability varies
        print(f"[pipeline] no LODES/BA workplaces for census level {level!r}: {exc}")
    # BA commuter figures, Germany only.
    if country == "DEU" and "ba_pendler" not in _CENSUS_SKIP:
        try:
            from pycensus.transport.mobility.regions.germany import ba_pendler

            pendler_gdf = ba_pendler.load(
                aoi=aoi, regions=states_arg, level=level, cache_dir=str(cache_dir)
            )
            pendler_cols = [c for c in GERMANY_BA_PENDLER_KEEP_COLUMNS if c in pendler_gdf.columns]
            census_gdf = census_gdf.merge(
                pendler_gdf[["GEOID", *sorted(pendler_cols)]], on="GEOID", how="left"
            )
        except Exception as exc:  # pragma: no cover - level/state availability varies
            print(f"[pipeline] no BA Pendlerstatistik for census level {level!r}: {exc}")
    return census_gdf


def _merge_level_dhc(
    census_gdf: gpd.GeoDataFrame, aoi: gpd.GeoDataFrame, states_arg: Optional[list], level: str, cache_dir: Path, country: str
) -> gpd.GeoDataFrame:
    """Merge the level's decennial race, sex and age columns by GEOID (USA only).

    Args:
        census_gdf: The level's polygons.
        aoi: Study area.
        states_arg: State list for the loader, or None.
        level: Census level.
        cache_dir: Loader cache folder.
        country: ISO3 code.

    Returns:
        `census_gdf` with the DHC columns, unchanged when not available.
    """
    # Without this merge the `dhc_*` fields are missing from the census shapes.
    try:
        if country != "USA":
            raise ValueError(f"no race/ethnicity census source for country={country!r}")
        if "dhc" in _CENSUS_SKIP:
            raise RuntimeError("left out (not chosen)")
        from pycensus.clients.us_census import dhc

        dhc_gdf = dhc.load(aoi=aoi, states=states_arg, level=level, cache_dir=str(cache_dir))
        # DHC is native at every level.
        assert dhc_gdf.empty or dhc_gdf.attrs.get("native_level"), (
            f"DHC fetch at level {level!r} was not native."
        )
        dhc_gdf = _restore_population_prefix(dhc_gdf, "dhc")
        dhc_cols = [c for c in DHC_KEEP_COLUMNS if c in dhc_gdf.columns]
        census_gdf = census_gdf.merge(dhc_gdf[["GEOID", *sorted(dhc_cols)]], on="GEOID", how="left")
    except Exception as exc:  # pragma: no cover - network/data availability varies
        print(f"[pipeline] no DHC race/gender/age data for census level {level!r}: {exc}")
    return census_gdf


def _crop_level_counts(
    census_gdf: gpd.GeoDataFrame, _raw_geom: gpd.GeoSeries, _full_geom: gpd.GeoSeries, _aoi_union: shapely.Geometry,
    aoi: gpd.GeoDataFrame, level: str, census_levels: tuple, loader: Callable, states_arg: Optional[list], cache_dir: Path,
) -> gpd.GeoDataFrame:
    """Scale the level's absolute columns to the part of each unit inside the AOI.

    Args:
        census_gdf: The level's clipped polygons with all source columns.
        _raw_geom: Loader geometry by `_raw_pos`.
        _full_geom: Geometry before the AOI clip by `_orig_pos`.
        _aoi_union: AOI polygon in the census CRS.
        aoi: Study area.
        level: Census level.
        census_levels: All levels, coarse to fine.
        loader: The level's census loader.
        states_arg: Regions for the loader, or None.
        cache_dir: Loader cache folder.

    Returns:
        `census_gdf` with cropped counts and without the helper columns.
    """
    # Clipped counts are scaled before densities are derived.
    _orig_area = census_gdf["_orig_area_m2"].to_numpy(dtype=float)
    _area_fraction = np.where(_orig_area > 0, census_gdf["area_m2"].to_numpy(dtype=float) / _orig_area, 1.0)
    _area_fraction = np.clip(_area_fraction, 0.0, 1.0)
    # Units inside count in full (coastal water must not shrink them); edge units are cropped.
    _fr_res, _fr_non = _area_fraction, _area_fraction
    _grp = _crop_group(loader, level, census_levels)
    _LAST_LEVEL_SOURCES[level] = _level_source(loader, level)
    if level == _grp[-1]:  # finest level of its source: built-area crop
        _fr_res, _fr_non = _built_fractions(gpd.GeoSeries(_raw_geom.reindex(census_gdf["_raw_pos"].to_numpy()).to_numpy(), crs=census_gdf.crs), _aoi_union)
    from transitlos.map.build import absolute_fields as _absolute_fields

    _non_scalable = {
        "GEOID", "_geo_idx", "_orig_pos", "_raw_pos", "geometry", "area_m2", "_orig_area_m2",
        "level_of_service", "h3_cell", "equity_flag",
    }
    _scale_cols = [
        c for c in _absolute_fields(list(census_gdf.columns))
        if c not in _non_scalable and pd.api.types.is_numeric_dtype(census_gdf[c])
    ]
    _shares = None
    if level != _grp[-1] and len(_grp) > 1:
        _shares = _aoi_crop_shares(census_gdf, _full_geom, aoi, _grp, level, loader, states_arg, cache_dir, _scale_cols)
    for c in _scale_cols:
        f_c = _fr_non if (c.startswith("lodes_wac_") or "workplaces" in c.lower()) else _fr_res
        if _shares is not None:
            f_c = np.where(np.isfinite(_shares.get(c, np.full(len(census_gdf), np.nan))), _shares.get(c, np.full(len(census_gdf), np.nan)), _shares["__pop__"])
            f_c = np.where(np.isfinite(f_c), f_c, _area_fraction)
        census_gdf[c] = census_gdf[c].to_numpy(dtype=float) * f_c
    census_gdf = census_gdf.drop(columns=["_orig_area_m2", "_orig_pos", "_raw_pos"])
    return census_gdf


def _derive_level_fields(
    census_gdf: gpd.GeoDataFrame, h3_grid: gpd.GeoDataFrame, populated_mask: np.ndarray, worldpop_only_population: bool
) -> gpd.GeoDataFrame:
    """Add shares, densities and flags, drop empty units and simplify.

    Args:
        census_gdf: The level's cropped polygons.
        h3_grid: The cells.
        populated_mask: Cells with population.
        worldpop_only_population: Map population is WorldPop's.

    Returns:
        The finished level.
    """
    census_gdf = _resample_missing_h3_counts(census_gdf, h3_grid, populated_mask)
    census_gdf = _add_share_columns(census_gdf)
    census_gdf = _add_pop_workplaces_columns(census_gdf)
    census_gdf = _add_derived_density_columns(census_gdf)
    census_gdf = _add_worldpop_outside_census_columns(census_gdf)
    census_gdf = _finalize_population_columns(census_gdf, True, worldpop_only_population)
    if GBA_VS_CENSUS_COLUMNS[0] not in census_gdf.columns:
        census_gdf = _add_gba_vs_census(census_gdf)
    census_gdf = _order_map_fields(census_gdf)
    # Occupancy rule of the H3 grids.
    census_gdf = filter_populated(census_gdf)
    # Development flag from the polygon's own density and LOS.
    pop_col = _population_column(census_gdf)
    census_gdf["equity_flag"] = equity_flag(
        census_gdf[development_density_column(census_gdf)].to_numpy(),
        census_gdf["level_of_service"].to_numpy(),
        census_gdf[pop_col].to_numpy() if pop_col else np.zeros(len(census_gdf)),
    )
    # Simplify (~3 m): US block tiles run out of memory otherwise.
    census_gdf["geometry"] = census_gdf.geometry.simplify(0.00003, preserve_topology=True)
    return census_gdf


def _census_geometries_with_score(
    h3_grid: gpd.GeoDataFrame,
    aoi: gpd.GeoDataFrame,
    states: tuple[str, ...],
    census_levels: tuple[str, ...],
    cache_dir: Path,
    country: str = "USA",
    census_module: str | None = None,
    chunk_h3_resolution: Optional[int] = None,
    worldpop_only_population: bool = False,
) -> dict[str, gpd.GeoDataFrame]:
    """Census polygons per level with the LOS of their cells, for the map.

    Args:
        h3_grid: Cells with LOS and population.
        aoi: Study area.
        states: USA state list.
        census_levels: Levels; replaced by the country's own outside the USA.
        cache_dir: Loader cache folder.
        country: ISO3 code.
        census_module: Census override.
        chunk_h3_resolution: H3 resolution of processing chunks, None for one pass.
        worldpop_only_population: Map population is WorldPop's.

    Returns:
        Level to polygons; empty for unsupported countries.
    """
    _LAST_LEVEL_SOURCES.clear()
    resolved = _census_loader_and_levels_for_map(country, census_module)
    if resolved is None:
        print(
            f"[pipeline] census-geometry map overlay not supported for country={country!r} -- "
            "skipping, map falls back to the h3 grid for this shape option"
        )
        return {}
    loader, levels = resolved
    if levels is not None:
        # `*_LEVELS` are finest first; the zoom bands need coarsest first.
        census_levels = tuple(reversed(levels))

    # Cell centres for the nearest-cell fallback.
    centroids = pd.Series(_h3_cell_centroids(h3_grid["h3_cell"]), index=h3_grid.index)
    result: dict[str, gpd.GeoDataFrame] = {}

    # Only the USA loader needs states.
    states_arg = list(states) if states else None
    for level in census_levels:
        _t0 = _time.time()
        if country == "CAN" and level in ("dissemination-area", "dissemination-block", "municipality", "province"):
            # StatCan ArcGIS polygons break the overlay: map layer skipped, values are in the H3 grid.
            print(f"[pipeline] skipping StatCan census level {level!r} for the map polygons")
            continue
        try:
            census_gdf = loader(aoi=aoi, states=states_arg, level=level, cache_dir=str(cache_dir))
        except Exception as exc:  # pragma: no cover - network/data availability varies per level
            print(f"[pipeline] skipping census level {level!r} for map: {exc}")
            continue
        print(f"[TIMING] {level}: loader took {_time.time()-_t0:.1f}s, rows={len(census_gdf)}")
        if census_gdf.empty:
            continue
        census_gdf = census_gdf.reset_index(drop=True)
        census_gdf["_geo_idx"] = census_gdf.index
        census_gdf, _raw_geom, _full_geom, _aoi_union = _clip_level_to_aoi(census_gdf, aoi)
        agg_result, populated_mask = _aggregate_cells_on_level(h3_grid, census_gdf, level, chunk_h3_resolution)
        census_gdf = _fill_level_from_cells(census_gdf, agg_result, h3_grid, centroids)
        census_gdf = _merge_level_workplaces(census_gdf, aoi, states_arg, level, cache_dir, country)
        census_gdf = _merge_level_dhc(census_gdf, aoi, states_arg, level, cache_dir, country)
        # Bare global names, once all sources are merged.
        census_gdf = _rename_canonical_columns(census_gdf)
        census_gdf = _crop_level_counts(
            census_gdf, _raw_geom, _full_geom, _aoi_union, aoi, level, census_levels, loader, states_arg, cache_dir
        )
        census_gdf = _derive_level_fields(census_gdf, h3_grid, populated_mask, worldpop_only_population)
        result[level] = census_gdf.drop(columns=["_geo_idx"])

    _harmonize_levels(result)
    return result


def _coalesce_suffix_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Resolve `_x`/`_y` merge pairs: one column if equal, else `<name>` and `<name>_other`."""
    import numpy as np
    xs = [c for c in df.columns if str(c).endswith("_x") and f"{str(c)[:-2]}_y" in df.columns]
    if not xs:
        return df
    df = df.copy()
    for cx in xs:
        base, cy = str(cx)[:-2], f"{str(cx)[:-2]}_y"
        if base in df.columns:
            continue
        same = np.allclose(pd.to_numeric(df[cx], errors="coerce").fillna(-1).to_numpy(float), pd.to_numeric(df[cy], errors="coerce").fillna(-1).to_numpy(float)) if pd.api.types.is_numeric_dtype(df[cx]) else bool((df[cx] == df[cy]).all())
        df[base] = df[cx]
        if same:
            df = df.drop(columns=[cx, cy])
        else:
            df = df.rename(columns={cy: f"{base}_other"}).drop(columns=[cx])
    return df


_COUNT_NAME = re.compile(r"(Population|Households|Workers|Commuters|Dwellings|Residents|Employed|Unemployed|[Jj]obs|_votes$|Units$|Births|Cars$|laborForce|housingUnits)")


# Population source per level: a level is cropped only from finer levels of its own source.
# Written to results/consistency.json, read by `pyCensus/tools/audit_level_totals.py`.
_LEVEL_SOURCE = {
    "_usa_map_census_loader": lambda lv: "dhc" if (lv == "block" or "acs5" in _CENSUS_SKIP) else "acs5",
    "_chile_map_census_loader": lambda lv: "ine_manzana" if lv == "manzana" else "ine_cl",
    "_mexico_census_loader": lambda lv: f"inegi_{lv}" if lv in ("block", "ageb") else "inegi_iter",
    "_germany_map_census_loader": lambda lv: "zensus_grid" if lv == "grid" else "destatis",
    "_spain_census_loader": lambda lv: "ine_section" if lv == "section" else "ine_municipal",
    "_israel_census_loader": lambda lv: f"cbs_{lv}",
}


def _level_source(loader: Callable, level: str) -> str:
    """Population source of a loader level."""
    name = getattr(loader, "__name__", str(loader))
    f = _LEVEL_SOURCE.get(name)
    return f(level) if f else name


def _crop_group(loader: Callable, level: str, census_levels: tuple) -> tuple:
    """Levels of the same source as `level`, coarse to fine."""
    src = _level_source(loader, level)
    return tuple(lv for lv in census_levels if _level_source(loader, lv) == src)


def _inside_share(j: pd.DataFrame, col: str, workplaces: bool, own: Optional[np.ndarray], u_of_row: np.ndarray, n_units: int) -> np.ndarray:
    """Inside-AOI share of `col` per coarse unit: sum(fine value x AOI fraction) / sum(fine value).

    When the fine sum covers under 90% of the unit's own value, the own value is the denominator (share capped at 1).

    Args:
        j: Fine units joined to coarse units (`_u`).
        col: Column of both levels.
        workplaces: Weigh by the workplaces fraction.
        own: The coarse units' own values of `col`, or None.
        u_of_row: Unit position to coarse row.
        n_units: Number of coarse rows.

    Returns:
        Shares 0-1, NaN without an own value.
    """
    v = pd.to_numeric(j[col], errors="coerce").fillna(0.0)
    fr = j["_fr_non"] if workplaces else j["_fr_res"]
    tot = v.groupby(j["_u"]).sum()
    ins = (v * fr).groupby(j["_u"]).sum()
    out = np.full(n_units, np.nan)
    for u, t in tot.items():
        if t > 0 and u_of_row[u] >= 0:
            r = u_of_row[u]
            ov = own[r] if own is not None else np.nan
            if not (np.isfinite(ov) and ov > 0):
                continue
            out[r] = ins.get(u, 0.0) / t if t >= 0.9 * ov else min(1.0, ins.get(u, 0.0) / ov)
    return out


def _aoi_crop_shares(
    census_gdf: gpd.GeoDataFrame,
    full_geom: gpd.GeoSeries,
    aoi: gpd.GeoDataFrame,
    census_levels: tuple,
    level: str,
    loader: Callable,
    states_arg: Optional[list],
    cache_dir: Path,
    columns: list,
) -> dict | None:
    """Share of each coarse unit's value inside the AOI, from the finer levels of the same source.

    Each column follows its own column, else its universe, weighted by the fine units' built-area fraction.

    Args:
        census_gdf: Coarse units with `_orig_pos`.
        full_geom: Unclipped geometry by `_orig_pos`.
        aoi: Study area.
        census_levels: All levels, coarse to fine.
        level: Coarse level.
        loader: Census loader.
        states_arg: Regions, or None.
        cache_dir: Loader cache folder.
        columns: Absolute columns to crop.

    Returns:
        Column (and `__pop__`) to shares 0-1, NaN without basis; None if no finer level loads.
    """
    import numpy as np

    try:
        from pycensus import vintage

        ext = full_geom.union_all()
        aoi_u = shapely.make_valid(aoi.to_crs(full_geom.crs).geometry.union_all())
        if ext.is_empty:
            return None
        if gpd.GeoSeries([ext], crs=full_geom.crs).to_crs(3857).area.iloc[0] / 1e6 > 60000:  # too large (a nation): load only the AOI
            ext = aoi_u
        finer = [lv for lv in reversed(census_levels[census_levels.index(level) + 1:])]  # finest first
        poly = gpd.GeoDataFrame({"_u": np.arange(len(full_geom))}, geometry=full_geom.to_numpy(), crs=full_geom.crs)
        idx_pos = {g: i for i, g in enumerate(census_gdf["_orig_pos"].to_numpy())}
        u_of_row = np.array([idx_pos.get(g, -1) for g in full_geom.index.to_numpy()])  # full_geom position -> census_gdf row
        frames = {}
        for lv in finer:
            key = (lv, round(float(ext.area), 9), len(full_geom))
            if key not in _CROP_FINE_CACHE:
                fine = loader(aoi=gpd.GeoDataFrame(geometry=[ext], crs=full_geom.crs), states=states_arg, level=lv, cache_dir=str(cache_dir))
                if fine is None or fine.empty:
                    _CROP_FINE_CACHE[key] = None
                else:
                    fine = _rename_canonical_columns(fine.reset_index(drop=True))
                    fg = fine.geometry.to_crs(full_geom.crs)
                    fr_res, fr_non = _built_fractions(fg, aoi_u)
                    rep = gpd.GeoDataFrame(fine.drop(columns="geometry"), geometry=fg.representative_point().to_numpy(), crs=full_geom.crs)
                    rep["_fr_res"], rep["_fr_non"] = fr_res, fr_non
                    _CROP_FINE_CACHE[key] = gpd.sjoin(rep, poly, how="inner", predicate="within")
            if _CROP_FINE_CACHE[key] is not None:
                frames[lv] = _CROP_FINE_CACHE[key]
        if not frames:
            return None

        res = {}
        for c in columns:
            workplaces = c.startswith("lodes_wac_") or "workplaces" in c.lower()
            bare = c.split("_", 1)[-1] if (c not in vintage.schema_types() and c.split("_", 1)[-1] in vintage.schema_types()) else c
            pre = c[: len(c) - len(bare)]
            cands = [c] + [n for nm in vintage.schema_universe_chain(bare) for n in (pre + nm, nm)]
            for name in cands:
                hit = next((lv for lv in finer if lv in frames and name in frames[lv].columns and pd.api.types.is_numeric_dtype(frames[lv][name])), None)
                if hit is None:
                    continue
                own = pd.to_numeric(census_gdf[name], errors="coerce").to_numpy(float) if name in census_gdf.columns else None
                if own is None:
                    continue
                res[c] = _inside_share(frames[hit], name, workplaces, own, u_of_row, len(census_gdf))
                break
        # No universe at a finer level: use the population share.
        for lv in finer:
            if lv in frames:
                pc = _census_population_column(frames[lv]) or ("population" if "population" in frames[lv].columns else None)
                if pc and pc in census_gdf.columns:
                    own = pd.to_numeric(census_gdf[pc], errors="coerce").to_numpy(float)
                    res["__pop__"] = _inside_share(frames[lv], pc, False, own, u_of_row, len(census_gdf))
                    break
        res.setdefault("__pop__", np.full(len(census_gdf), np.nan))
        print(f"[pipeline] AOI crop shares for {level!r} from {sorted(frames)}: people share per unit " + ", ".join(f"{g}:{v:.2f}" for g, v in zip(census_gdf['GEOID'].astype(str).head(20), res['__pop__'][:20])), flush=True)
        return res
    except Exception as exc:  # pragma: no cover - data availability varies
        print(f"[pipeline] AOI crop shares from the finer levels unavailable ({type(exc).__name__}: {exc}); area share kept")
        return None


# (level, extent, units) -> units with their AOI fractions
_CROP_FINE_CACHE: dict = {}


def _harmonize_levels(by_level: dict) -> None:
    """Resolve merge suffixes; levels are not rescaled to one another."""
    for k in list(by_level):
        if by_level[k] is not None and len(by_level[k]):
            by_level[k] = _coalesce_suffix_pairs(by_level[k])


def _map_layers(
    config: object, h3_by_resolution: dict, census_by_level: Optional[dict], access_gdf: object, development_gdf: Optional[gpd.GeoDataFrame]
) -> tuple:
    """Layers the map draws; with `config.map_finest_only` only the finest grid and census level.

    Args:
        config: City settings.
        h3_by_resolution: Cells per resolution.
        census_by_level: Polygons per level.
        access_gdf: Street access frame or parquet path.
        development_gdf: Development polygons.

    Returns:
        (h3_by_resolution, census_by_level, access_gdf, development_gdf).
    """
    if not getattr(config, "map_finest_only", False):
        return h3_by_resolution, census_by_level, access_gdf, development_gdf
    finest = max(h3_by_resolution)
    levels = census_by_level or {}
    census = {k: levels[k] for k in [max(levels, key=lambda k: len(levels[k]))]} if levels else {}   # the finest = the most units
    edges = gpd.read_parquet(access_gdf) if isinstance(access_gdf, (str, Path)) else access_gdf
    return {finest: h3_by_resolution[finest]}, census, edges.iloc[:0], None
