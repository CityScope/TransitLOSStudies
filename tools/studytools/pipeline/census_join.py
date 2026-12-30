"""Joins census polygons onto the cells, per country."""
from __future__ import annotations

from pathlib import Path
from typing import Callable
import geopandas as gpd
import h3
import numpy as np

import pandas as pd
import time as _time_mod

from .base import (
    ACS_INTERPOLATED_KEEP_COLUMNS,
    ACS_KEEP_COLUMNS,
    LODES_KEEP_COLUMNS,
    LODES_LEVELS,
    MAP_CENSUS_LEVELS,
    US_HOUSING_KEEP_COLUMNS,
    US_LAST_ELECTION_COLUMNS,
    US_PRECINCT_ELECTION_KEEP,
    US_RELIGION_KEEP_COLUMNS,
    _CENSUS_SKIP,
    _acs_interpolated_census_loader,
    _us_housing_loader,
    _us_last_election_loader,
    _us_precinct_elections_loader,
    _us_religion_loader,
    _usa_map_census_loader,
)
from .census_join_parts import (
    _apportion_columns,
    _candidate_cells,
    _label_resolution,
    _load_levels,
    _locate_cells,
    _median_area_km2,
    _rescale_to_targets,
    _set_source_population,
)
from .join_support import (
    _source_left_out,
)
from .loaders_europe import (
    ANDORRA_KEEP_COLUMNS,
    ANDORRA_LEVELS,
    CANADA_KEEP_COLUMNS,
    CANADA_LEVELS,
    CHILE_CASEN_KEEP_COLUMNS,
    CHILE_CASEN_LEVELS,
    CHILE_KEEP_COLUMNS,
    CHILE_LEVELS,
    CHILE_MANZANA_KEEP_COLUMNS,
    CHILE_SII_KEEP_COLUMNS,
    CHILE_SII_LEVELS,
    GERMANY_ADMIN_LEVELS,
    GERMANY_BA_KEEP_COLUMNS,
    GERMANY_BA_LEVELS,
    GERMANY_BA_PENDLER_KEEP_COLUMNS,
    GERMANY_ELECTION_KEEP,
    GERMANY_KEEP_COLUMNS,
    GERMANY_LEVELS,
    MID_HAMBURG_KEEP_COLUMNS,
    TORONTO_PROFILE_KEEP_COLUMNS,
    _andorra_census_loader,
    _canada_census_loader,
    _chile_casen_census_loader,
    _chile_census_loader,
    _chile_manzana_loader,
    _chile_map_census_loader,
    _chile_sii_census_loader,
    _germany_census_loader,
    _germany_map_census_loader,
    _hamburg_elections_loader,
    _join_zensus_grid_population,
    _mid_hamburg_loader,
    _toronto_profile_levels,
    _toronto_profile_loader,
)
from .loaders_spain import (
    DONOSTIA_PMUS_KEEP_COLUMNS,
    EM_CAPV_KEEP_COLUMNS,
    EUSKADI_KEEP_COLUMNS,
    EUSKADI_LEVELS,
    EUSTAT_MUNICIPAL_KEEP_COLUMNS,
    EUSTAT_MUNICIPAL_LEVELS,
    SPAIN_KEEP_COLUMNS,
    SPAIN_LEVELS,
    _donostia_pmus_loader,
    _em_capv_loader,
    _euskadi_census_loader,
    _eustat_municipal_loader,
    _spain_census_loader,
)
from .loaders_world import (
    IMEPLAN_EOD_KEEP_COLUMNS,
    INEGI_KEEP_COLUMNS,
    INEGI_LEVELS,
    ISRAEL_COMMUTE_KEEP_COLUMNS,
    ISRAEL_KEEP_COLUMNS,
    ISRAEL_LEVELS,
    TAIPEI_MODE_USE_KEEP_COLUMNS,
    TAIWAN_KEEP_COLUMNS,
    TAIWAN_LEVELS,
    _imeplan_eod_loader,
    _israel_census_loader,
    _israel_commute_loader,
    _mexico_census_loader,
    _taipei_mode_use_loader,
    _taiwan_census_loader,
)

#: `geohierarchy.resolution.ResolutionRules` of the label (None = defaults); a study may set it
RESOLUTION_RULES = None


def _join_polygon_stats_lightweight(join_fn: Callable, h3_grid: gpd.GeoDataFrame, *args: object, **kwargs: object) -> gpd.GeoDataFrame:
    """Run a join on a `h3_cell`+`population` projection of the grid to save memory.

    The whole grid is joined at once: chunks would count boundary polygons twice.

    Args:
        join_fn: `_join_census`, `_join_race` or `_join_jobs`.
        h3_grid: Full grid; gets the new columns.
        *args: Passed to `join_fn`.
        **kwargs: Passed to `join_fn`.

    Returns:
        `h3_grid` with the new columns and `population`.
    """
    # The geometry column stays so the frame keeps its `crs`.
    light_cols = ["h3_cell", "population"]
    if h3_grid.geometry.name not in light_cols:
        light_cols.append(h3_grid.geometry.name)
    light = h3_grid[light_cols].copy()
    before_cols = set(light.columns)
    light = join_fn(light, *args, **kwargs)
    new_cols = [c for c in light.columns if c not in before_cols]
    for c in new_cols:
        h3_grid[c] = light[c]
    # Copy `population` back: the Zensus grid replaces it in place.
    h3_grid["population"] = light["population"]
    return h3_grid


def _join_polygon_stats(
    h3_grid: gpd.GeoDataFrame, aoi: gpd.GeoDataFrame, states: tuple, levels: tuple, cache_dir: Path, loader: Callable,
    keep_columns: set, prefix: str,
) -> gpd.GeoDataFrame:
    """`_join_polygon_stats_impl` unless the source is left out.

    Args:
        h3_grid: Cells.
        aoi: Study area.
        states: Regions.
        levels: Census levels.
        cache_dir: Cache folder.
        loader: Census loader.
        keep_columns: Prefixed columns to keep.
        prefix: Source column prefix.

    Returns:
        The joined cells.
    """
    left = _source_left_out(loader)
    if left:
        print(f"[pipeline] census source {left}: left out (not chosen), not downloaded", flush=True)
        return h3_grid
    return _join_polygon_stats_impl(h3_grid, aoi, states, levels, cache_dir, loader, keep_columns, prefix)


def _join_survey_units(
    h3_grid: gpd.GeoDataFrame, aoi: gpd.GeoDataFrame, states: tuple, cache_dir: Path, levels: str | tuple, loader: Callable,
    keep: set, prefix: str, label: str,
) -> gpd.GeoDataFrame:
    """`_join_survey_units_impl` unless the survey is left out.

    Args:
        h3_grid: Cells.
        aoi: Study area.
        states: Regions.
        cache_dir: Cache folder.
        levels: One level or a finest-first tuple.
        loader: Survey loader.
        keep: Prefixed columns to keep.
        prefix: Column prefix.
        label: Name in the log.

    Returns:
        The joined cells.
    """
    left = _source_left_out(loader)
    if left:
        print(f"[pipeline] census source {left}: left out (not chosen), not downloaded", flush=True)
        return h3_grid
    return _join_survey_units_impl(h3_grid, aoi, states, cache_dir, levels, loader, keep, prefix, label)


def _join_polygon_stats_impl(
    h3_grid: gpd.GeoDataFrame,
    aoi: gpd.GeoDataFrame,
    states: tuple[str, ...],
    levels: tuple[str, ...],
    cache_dir: Path,
    loader: Callable,
    keep_columns: set,
    prefix: str,
) -> gpd.GeoDataFrame:
    """Join a census source onto the cells.

    Counts are split over the cells of each polygon (floor area or finer-level people); rates are broadcast.
    The AOI is the full metro area, never the core.

    Args:
        h3_grid: Cells with `h3_cell` and `population`.
        aoi: Study area.
        states: Regions for the loader.
        levels: Census levels.
        cache_dir: Cache folder.
        loader: `(aoi, states, level, cache_dir) -> GeoDataFrame`.
        keep_columns: Prefixed columns to keep.
        prefix: Source column prefix.

    Returns:
        Copy of the cells with the columns, same index; the cells themselves without any level.
    """
    states_arg = list(states) if states else None
    # The finest level places the people by floor area; coarser resident columns then follow those cell populations.
    loaded = _load_levels(loader, aoi, states_arg, levels, cache_dir, prefix)
    if not loaded:
        return h3_grid
    # Row numbers are positional: use a clean index (a copy) and restore the caller's.
    original_index = h3_grid.index
    h3_grid = h3_grid.reset_index(drop=True)
    cells = _candidate_cells(h3_grid)
    targets: dict = {}   # count column -> AOI total at the finest level that has it

    best_pop = None  # people per row, weight of coarser levels
    if "population_worldpop" in h3_grid.columns:
        best_pop = np.nan_to_num(pd.to_numeric(h3_grid["population"], errors="coerce").to_numpy(float))
    for level in sorted(loaded, key=lambda lv: _median_area_km2(loaded[lv])):   # finest first
        census_gdf = loaded[level]
        pairs = _locate_cells(census_gdf, cells, aoi, prefix, level, best_pop)
        _tc = _time_mod.time()
        _label_resolution(h3_grid, census_gdf, pairs, prefix, level, RESOLUTION_RULES)
        pop_src = _set_source_population(h3_grid, census_gdf, pairs)
        _apportion_columns(h3_grid, census_gdf, pairs, cells, best_pop, targets, keep_columns, prefix, level)
        if best_pop is None and pop_src is not None:  # the finest level weights the coarser ones
            keep_pop = pop_src if pop_src.startswith(prefix) else f"{prefix}{pop_src}"
            if keep_pop in h3_grid.columns and np.nansum(pd.to_numeric(h3_grid[keep_pop], errors="coerce").to_numpy(float)) > 0:
                best_pop = np.nan_to_num(pd.to_numeric(h3_grid[keep_pop], errors="coerce").to_numpy(float))
        print(f"[TIMING] census join {prefix}{level}: apportioning + per-column scatter took {_time_mod.time()-_tc:.1f}s")

    _rescale_to_targets(h3_grid, targets, prefix)
    h3_grid.index = original_index
    return h3_grid


def _join_survey_units_impl(
    h3_grid: gpd.GeoDataFrame, aoi: gpd.GeoDataFrame, states: tuple, cache_dir: Path, levels: str | tuple, loader: Callable,
    keep: set, prefix: str, label: str,
) -> gpd.GeoDataFrame:
    """Join one travel survey on its own zoning; unchanged grid when it fails.

    Args:
        h3_grid: Cells.
        aoi: Study area.
        states: Regions.
        cache_dir: Cache folder.
        levels: One level or a finest-first tuple.
        loader: Survey loader.
        keep: Prefixed columns to keep.
        prefix: Column prefix.
        label: Name in the log.

    Returns:
        The joined cells.
    """
    try:
        return _join_polygon_stats(h3_grid, aoi, states, (levels,) if isinstance(levels, str) else tuple(levels), cache_dir, loader, keep, prefix)
    except Exception as exc:  # pragma: no cover - network/data availability varies
        print(f"[pipeline] skipping {label} join: {exc}")
        return h3_grid


def _join_census_usa(
    h3_grid: gpd.GeoDataFrame, aoi: gpd.GeoDataFrame, states: tuple, census_levels: tuple, cache_dir: Path, skip: tuple
) -> gpd.GeoDataFrame:
    """USA sources: ACS, ACS on blocks, religion, housing and elections.

    Args:
        h3_grid: Cells.
        aoi: Study area.
        states: States.
        census_levels: ACS levels.
        cache_dir: Cache folder.
        skip: Source families left out.

    Returns:
        `h3_grid` with the columns joined.
    """
    from pycensus.clients.us_census import acs5 as acs

    if "acs5" not in skip:
        h3_grid = _join_polygon_stats(
            h3_grid, aoi, states, census_levels, cache_dir, acs.load, ACS_KEEP_COLUMNS, "acs5_"
        )
    # Also ACS5 counts interpolated to DHC blocks, as `*_interpolated`.
    try:
        if "acs5" in skip:
            raise RuntimeError("skipped (not chosen)")
        h3_grid = _join_polygon_stats(
            h3_grid,
            aoi,
            states,
            ("block",),
            cache_dir,
            _acs_interpolated_census_loader,
            ACS_INTERPOLATED_KEEP_COLUMNS,
            "acs5_",
        )
    except Exception as exc:  # pragma: no cover - network/data availability varies
        print(f"[pipeline] skipping ACS->DHC-block interpolation: {exc}")
    # Religion: 2020 U.S. Religion Census per county.
    try:
        if "religion" in skip:
            raise RuntimeError("skipped (not chosen)")
        h3_grid = _join_polygon_stats(
            h3_grid, aoi, states, ("county",), cache_dir, _us_religion_loader, US_RELIGION_KEEP_COLUMNS, "usrc_"
        )
    except Exception as exc:  # pragma: no cover - network/data availability varies
        print(f"[pipeline] skipping US religion join: {exc}")
    # Housing prices, rents and tenure per tract.
    try:
        if "housing_history" in skip:
            raise RuntimeError("skipped (not chosen)")
        h3_grid = _join_polygon_stats(
            h3_grid, aoi, states, ("tract",), cache_dir, _us_housing_loader, US_HOUSING_KEEP_COLUMNS, "ushs_"
        )
    except Exception as exc:  # pragma: no cover - network/data availability varies
        print(f"[pipeline] skipping US housing join: {exc}")
    try:  # precinct elections
        if "elections" in skip:
            raise RuntimeError("skipped (not chosen)")
        h3_grid = _join_polygon_stats(
            h3_grid, aoi, states, ("tract",), cache_dir, _us_precinct_elections_loader, US_PRECINCT_ELECTION_KEEP, ""
        )
    except Exception as exc:  # pragma: no cover - network/data availability varies
        print(f"[pipeline] skipping US precinct elections join: {exc}")
    # 2024 presidential election per county (MIT MEDSL).
    try:
        if "elections" in skip:
            raise RuntimeError("skipped (not chosen)")
        h3_grid = _join_polygon_stats(
            h3_grid, aoi, states, ("county",), cache_dir, _us_last_election_loader, US_LAST_ELECTION_COLUMNS, ""
        )
    except Exception as exc:  # pragma: no cover - network/data availability varies
        print(f"[pipeline] skipping last-election join: {exc}")
    return h3_grid


def _join_census_esp(h3_grid: gpd.GeoDataFrame, aoi: gpd.GeoDataFrame, states: tuple, cache_dir: Path) -> gpd.GeoDataFrame:
    """Spain: INE, Eustat and Basque travel surveys.

    Args:
        h3_grid: Cells.
        aoi: Study area.
        states: Regions.
        cache_dir: Cache folder.

    Returns:
        `h3_grid` with the columns joined.
    """
    h3_grid = _join_polygon_stats(
        h3_grid, aoi, states, SPAIN_LEVELS, cache_dir, _spain_census_loader, SPAIN_KEEP_COLUMNS, "ine_"
    )
    try:
        h3_grid = _join_polygon_stats(
            h3_grid,
            aoi,
            states,
            EUSTAT_MUNICIPAL_LEVELS,
            cache_dir,
            _eustat_municipal_loader,
            EUSTAT_MUNICIPAL_KEEP_COLUMNS,
            "eustat_",
        )
    except Exception as exc:  # pragma: no cover - network/data availability varies
        print(f"[pipeline] skipping Eustat municipal indicators join: {exc}")
    h3_grid = _join_survey_units(h3_grid, aoi, states, cache_dir, "auzoa", _donostia_pmus_loader, DONOSTIA_PMUS_KEEP_COLUMNS, "donpmus_",
                                 "Donostia PMUS neighbourhoods")
    h3_grid = _join_survey_units(h3_grid, aoi, states, cache_dir, "eustat_zone", _em_capv_loader, EM_CAPV_KEEP_COLUMNS, "emcapv_",
                                 "Basque mobility study 2021 comarcas")
    from .spain_modes import join_mode_shares

    return join_mode_shares(h3_grid, cache_dir)


def _join_census_isr(h3_grid: gpd.GeoDataFrame, aoi: gpd.GeoDataFrame, states: tuple, cache_dir: Path) -> gpd.GeoDataFrame:
    """Israel: CBS census and mode to work.

    Args:
        h3_grid: Cells.
        aoi: Study area.
        states: Regions.
        cache_dir: Cache folder.

    Returns:
        `h3_grid` with the columns joined.
    """
    h3_grid = _join_polygon_stats(
        h3_grid, aoi, states, ISRAEL_LEVELS, cache_dir, _israel_census_loader, ISRAEL_KEEP_COLUMNS, "cbs_"
    )
    # Census 2022 mode to work (CBS public-use file).
    try:
        h3_grid = _join_polygon_stats(
            h3_grid, aoi, states, ("commute_area",), cache_dir, _israel_commute_loader, ISRAEL_COMMUTE_KEEP_COLUMNS, "cbscommute_"
        )
    except Exception as exc:  # pragma: no cover - network/data availability varies
        print(f"[pipeline] skipping Israel census mode-to-work join: {exc}")
    return h3_grid


def _join_census_can(h3_grid: gpd.GeoDataFrame, aoi: gpd.GeoDataFrame, states: tuple, cache_dir: Path) -> gpd.GeoDataFrame:
    """Canada: StatCan and Toronto neighbourhood profiles.

    Args:
        h3_grid: Cells.
        aoi: Study area.
        states: Regions.
        cache_dir: Cache folder.

    Returns:
        `h3_grid` with the columns joined.
    """
    h3_grid = _join_polygon_stats(
        h3_grid, aoi, states, CANADA_LEVELS, cache_dir, _canada_census_loader, CANADA_KEEP_COLUMNS, "statcan_"
    )
    # Toronto neighbourhood profiles (2021 Census), also the source when StatCan refuses the connection.
    try:
        h3_grid = _join_polygon_stats(
            h3_grid, aoi, states, _toronto_profile_levels(cache_dir), cache_dir, _toronto_profile_loader, TORONTO_PROFILE_KEEP_COLUMNS, "statcan_"
        )
    except Exception as exc:  # pragma: no cover - network/data availability varies
        print(f"[pipeline] skipping Toronto neighbourhood profile join: {exc}")
    return h3_grid


def _join_census_chl(h3_grid: gpd.GeoDataFrame, aoi: gpd.GeoDataFrame, states: tuple, cache_dir: Path) -> gpd.GeoDataFrame:
    """Chile: census, manzana, Casen and SII.

    Args:
        h3_grid: Cells.
        aoi: Study area.
        states: Regions.
        cache_dir: Cache folder.

    Returns:
        `h3_grid` with the columns joined.
    """
    h3_grid = _join_polygon_stats(
        h3_grid, aoi, states, CHILE_LEVELS, cache_dir, _chile_census_loader, CHILE_KEEP_COLUMNS, "ine_cl_"
    )
    # Censo 2017 at block (manzana) level.
    try:
        h3_grid = _join_polygon_stats(
            h3_grid, aoi, states, ("manzana",), cache_dir, _chile_manzana_loader, CHILE_MANZANA_KEEP_COLUMNS, "ine_cl_"
        )
    except Exception as exc:  # pragma: no cover - network/data availability varies
        print(f"[pipeline] skipping Chile manzana join: {exc}")
    try:
        h3_grid = _join_polygon_stats(
            h3_grid,
            aoi,
            states,
            CHILE_CASEN_LEVELS,
            cache_dir,
            _chile_casen_census_loader,
            CHILE_CASEN_KEEP_COLUMNS,
            "casen_cl_",
        )
    except Exception as exc:  # pragma: no cover - network/data availability varies
        print(f"[pipeline] skipping Chile Casen SAE comunal poverty join: {exc}")
    try:
        h3_grid = _join_polygon_stats(
            h3_grid,
            aoi,
            states,
            CHILE_SII_LEVELS,
            cache_dir,
            _chile_sii_census_loader,
            CHILE_SII_KEEP_COLUMNS,
            "sii_cl_",
        )
    except Exception as exc:  # pragma: no cover - network/data availability varies
        print(f"[pipeline] skipping Chile SII comunal workplaces join: {exc}")
    return h3_grid


def _join_census_deu(h3_grid: gpd.GeoDataFrame, aoi: gpd.GeoDataFrame, states: tuple, cache_dir: Path) -> gpd.GeoDataFrame:
    """Germany: Zensus grid, Destatis, Hamburg elections and survey.

    Args:
        h3_grid: Cells.
        aoi: Study area.
        states: Regions.
        cache_dir: Cache folder.

    Returns:
        `h3_grid` with the columns joined.
    """
    # Zensus grid first: polygon totals are shared by `population`.
    try:
        if "zensus_grid" in _CENSUS_SKIP:
            raise RuntimeError("left out (not chosen)")
        h3_grid = _join_zensus_grid_population(h3_grid, aoi, cache_dir)
    except Exception as exc:  # pragma: no cover - network/data availability varies
        print(f"[pipeline] skipping Zensus grid population replacement: {exc}")
    h3_grid = _join_polygon_stats(
        h3_grid, aoi, states, GERMANY_ADMIN_LEVELS, cache_dir, _germany_census_loader, GERMANY_KEEP_COLUMNS, "destatis_"
    )
    try:  # latest elections per Wahlbezirk
        h3_grid = _join_polygon_stats(
            h3_grid, aoi, states, ("wahlbezirk",), cache_dir, _hamburg_elections_loader, GERMANY_ELECTION_KEEP, ""
        )
    except Exception as exc:  # pragma: no cover - network/data availability varies
        print(f"[pipeline] skipping Hamburg elections join: {exc}")
    return _join_survey_units(h3_grid, aoi, states, cache_dir, ("bezirk", "kreis"), _mid_hamburg_loader, MID_HAMBURG_KEEP_COLUMNS, "midhh_",
                              "Hamburg MiD Bezirke")


def _join_census(
    h3_grid: gpd.GeoDataFrame,
    aoi: gpd.GeoDataFrame,
    states: tuple[str, ...],
    census_levels: tuple[str, ...],
    cache_dir: Path,
    country: str = "USA",
    census_module: str | None = None,
    skip: tuple[str, ...] = (),
) -> gpd.GeoDataFrame:
    """Join the national census onto the cells, by `country` (ISO3) or `census_module`.

    Args:
        h3_grid: Cells.
        aoi: Study area.
        states: Regions.
        census_levels: USA ACS levels.
        cache_dir: Cache folder.
        country: ISO3 code.
        census_module: "euskadi" overrides the country.
        skip: USA source families left out (`CityConfig.census_skip`).

    Returns:
        The joined cells; unchanged for unsupported countries.
    """
    if census_module == "euskadi":
        return _join_polygon_stats(
            h3_grid, aoi, states, EUSKADI_LEVELS, cache_dir, _euskadi_census_loader, EUSKADI_KEEP_COLUMNS, "eustat_"
        )
    if country == "USA":
        return _join_census_usa(h3_grid, aoi, states, census_levels, cache_dir, skip)
    if country == "MEX":
        h3_grid = _join_polygon_stats(
            h3_grid, aoi, states, INEGI_LEVELS, cache_dir, _mexico_census_loader, INEGI_KEEP_COLUMNS, "inegi_"
        )
        return _join_survey_units(h3_grid, aoi, states, cache_dir, ("ageb", "microzone", "centralidad"), _imeplan_eod_loader, IMEPLAN_EOD_KEEP_COLUMNS, "imepeod_",
                                  "Guadalajara EOD 2023")
    if country == "ESP":
        return _join_census_esp(h3_grid, aoi, states, cache_dir)
    if country == "ISR":
        return _join_census_isr(h3_grid, aoi, states, cache_dir)
    if country == "CAN":
        return _join_census_can(h3_grid, aoi, states, cache_dir)
    if country == "AND":
        return _join_polygon_stats(
            h3_grid, aoi, states, ANDORRA_LEVELS, cache_dir, _andorra_census_loader, ANDORRA_KEEP_COLUMNS, "estadisticaad_"
        )
    if country == "TWN":
        h3_grid = _join_polygon_stats(
            h3_grid, aoi, states, TAIWAN_LEVELS, cache_dir, _taiwan_census_loader, TAIWAN_KEEP_COLUMNS, "moi_"
        )
        return _join_survey_units(h3_grid, aoi, states, cache_dir, ("district", "traffic_zone"), _taipei_mode_use_loader, TAIPEI_MODE_USE_KEEP_COLUMNS, "tpemode_",
                                  "Taipei district mode use")
    if country == "CHL":
        return _join_census_chl(h3_grid, aoi, states, cache_dir)
    if country == "DEU":
        return _join_census_deu(h3_grid, aoi, states, cache_dir)
    print(
        f"[pipeline] census join not yet supported for country={country!r} "
        "(pycensus module exists but is unaudited/unwired for this study) -- skipping, 0 census columns"
    )
    return h3_grid


def _join_jobs(
    h3_grid: gpd.GeoDataFrame,
    aoi: gpd.GeoDataFrame,
    states: tuple[str, ...],
    cache_dir: Path,
    country: str = "USA",
) -> gpd.GeoDataFrame:
    """Join workplaces (USA LODES, Germany BA with commuters).

    Args:
        h3_grid: Cells.
        aoi: Study area.
        states: Regions.
        cache_dir: Cache folder.
        country: ISO3 code.

    Returns:
        The joined cells; unchanged for other countries or failures of the commuter source.
    """
    if country == "USA":
        from pycensus.economy.employment.regions.usa import lodes_wac as lodes

        def _loader(aoi: gpd.GeoDataFrame, states: list, level: str, cache_dir: str) -> gpd.GeoDataFrame:
            """Workplaces loader of the country."""
            return lodes.load_wac(aoi=aoi, states=states, level=level, cache_dir=cache_dir)

        return _join_polygon_stats(
            h3_grid, aoi, states, LODES_LEVELS, cache_dir, _loader, LODES_KEEP_COLUMNS, "lodes_wac_"
        )
    if country == "DEU":
        from pycensus.economy.employment.regions.germany import ba
        from pycensus.transport.mobility.regions.germany import ba_pendler

        def _loader(aoi: gpd.GeoDataFrame, states: list, level: str, cache_dir: str) -> gpd.GeoDataFrame:
            """Workplaces loader of the country."""
            return ba.load(
                aoi=aoi, regions=states, level=level, cache_dir=cache_dir, data_dir=str(Path(cache_dir) / "germany")
            )

        if "ba_workplaces" not in _CENSUS_SKIP:
            h3_grid = _join_polygon_stats(
                h3_grid, aoi, states, GERMANY_BA_LEVELS, cache_dir, _loader, GERMANY_BA_KEEP_COLUMNS, "ba_"
            )

        # BA commuter figures, non-fatal.
        def _pendler_loader(aoi: gpd.GeoDataFrame, states: list, level: str, cache_dir: str) -> gpd.GeoDataFrame:
            """German commuter loader."""
            return ba_pendler.load(
                aoi=aoi, regions=states, level=level, cache_dir=cache_dir, data_dir=str(Path(cache_dir) / "germany")
            )

        try:
            if "ba_pendler" in _CENSUS_SKIP:
                raise RuntimeError("left out (not chosen)")
            h3_grid = _join_polygon_stats(
                h3_grid, aoi, states, GERMANY_BA_LEVELS, cache_dir, _pendler_loader,
                GERMANY_BA_PENDLER_KEEP_COLUMNS, "ba_pendler_",
            )
        except Exception as exc:  # pragma: no cover - level/state availability varies
            print(f"[pipeline] no BA Pendlerstatistik for country={country!r}: {exc}")
        return h3_grid
    print(f"[pipeline] no LODES-equivalent workplaces source for country={country!r} -- skipping workplaces join")
    return h3_grid


def _census_loader_and_levels_for_map(
    country: str, census_module: str | None
) -> tuple[Callable[..., gpd.GeoDataFrame], tuple[str, ...]] | None:
    """Loader and levels (finest first) of the map's census shapes, as `_join_census`.

    Args:
        country: ISO3 code.
        census_module: "euskadi" overrides the country.

    Returns:
        (loader, levels), or None when unsupported.
    """
    if census_module == "euskadi":
        return _euskadi_census_loader, EUSKADI_LEVELS
    if country == "USA":
        # Finest first like the other countries: the caller reverses it.
        return _usa_map_census_loader, tuple(reversed(MAP_CENSUS_LEVELS))
    if country == "MEX":
        return _mexico_census_loader, INEGI_LEVELS
    if country == "ESP":
        return _spain_census_loader, SPAIN_LEVELS
    if country == "ISR":
        return _israel_census_loader, ISRAEL_LEVELS
    if country == "CAN":
        return _canada_census_loader, CANADA_LEVELS
    if country == "AND":
        return _andorra_census_loader, ANDORRA_LEVELS
    if country == "TWN":
        return _taiwan_census_loader, TAIWAN_LEVELS
    if country == "CHL":
        return _chile_map_census_loader, ("manzana",) + CHILE_LEVELS  # the manzana table is what the H3 cells are built from
    if country == "DEU":
        return _germany_map_census_loader, GERMANY_LEVELS
    return None


def _census_polygon_agg_chunked(
    pts: gpd.GeoDataFrame,
    pts_h3_cell: pd.Series,
    census_gdf: gpd.GeoDataFrame,
    chunk_h3_resolution: int,
) -> pd.DataFrame:
    """Chunked, exact form of the per-polygon LOS mean and population sum (partial sums per parent cell).

    Args:
        pts: Populated cells with `level_of_service` and `population`.
        pts_h3_cell: Their H3 ids.
        census_gdf: Polygons with `_geo_idx`.
        chunk_h3_resolution: Parent resolution of a chunk.

    Returns:
        `_geo_idx`, `level_of_service`, `_h3_fallback_population` (people).
    """
    from geohierarchy import GeoHierarchy
    from geohierarchy.aggregation import Sum

    chunk_ids = np.array([h3.cell_to_parent(c, chunk_h3_resolution) for c in pts_h3_cell])
    census_mini = census_gdf[["_geo_idx", "geometry"]].copy()

    wlos_parts: list[pd.DataFrame] = []
    wpop_parts: list[pd.DataFrame] = []
    exact_pop_parts: list[pd.DataFrame] = []
    for parent in pd.unique(chunk_ids):
        pts_chunk = pts.loc[chunk_ids == parent]
        if pts_chunk.empty:
            continue
        pts_chunk = pts_chunk.copy()
        pts_chunk["_weighted_los"] = pts_chunk["level_of_service"].to_numpy(dtype=float) * pts_chunk[
            "population"
        ].to_numpy(dtype=float)

        hierarchy = GeoHierarchy(crs=census_gdf.crs)
        hierarchy.add_level("_census_map_level", census_mini, id_col="_geo_idx")
        hierarchy.add_vector_data(
            pts_chunk,
            level="_census_map_level",
            columns=["_weighted_los", "population"],
            agg={
                "_weighted_los": Sum(geoweighted=False),
                "population": Sum(geoweighted=False),
            },
            fill_null=0.0,
            intersection_mode="intersects",
        )
        _hier_id_col = hierarchy.id_cols["_census_map_level"]
        part = hierarchy["_census_map_level"][[_hier_id_col, "_weighted_los", "population"]]
        wlos_parts.append(part[[_hier_id_col, "_weighted_los"]].rename(columns={_hier_id_col: "_geo_idx"}))
        wpop_parts.append(
            part[[_hier_id_col, "population"]].rename(columns={_hier_id_col: "_geo_idx", "population": "_wpop"})
        )

        hierarchy2 = GeoHierarchy(crs=census_gdf.crs)
        hierarchy2.add_level("_census_map_level", census_mini, id_col="_geo_idx")
        hierarchy2.add_vector_data(
            pts_chunk,
            level="_census_map_level",
            columns=["population"],
            agg={"population": Sum(geoweighted=True)},
            fill_null=0.0,
            intersection_mode="exact",
        )
        _hier_id_col2 = hierarchy2.id_cols["_census_map_level"]
        exact_pop_parts.append(
            hierarchy2["_census_map_level"][[_hier_id_col2, "population"]].rename(
                columns={_hier_id_col2: "_geo_idx", "population": "_exact_pop"}
            )
        )

    result = census_gdf[["_geo_idx"]].copy()
    if wlos_parts:
        wlos_total = pd.concat(wlos_parts, ignore_index=True).groupby("_geo_idx", as_index=False)["_weighted_los"].sum()
        wpop_total = pd.concat(wpop_parts, ignore_index=True).groupby("_geo_idx", as_index=False)["_wpop"].sum()
        exact_pop_total = pd.concat(exact_pop_parts, ignore_index=True).groupby("_geo_idx", as_index=False)["_exact_pop"].sum()
        result = result.merge(wlos_total, on="_geo_idx", how="left")
        result = result.merge(wpop_total, on="_geo_idx", how="left")
        result = result.merge(exact_pop_total, on="_geo_idx", how="left")
    else:
        result["_weighted_los"] = np.nan
        result["_wpop"] = np.nan
        result["_exact_pop"] = np.nan
    result["_weighted_los"] = result["_weighted_los"].fillna(0.0)
    result["_wpop"] = result["_wpop"].fillna(0.0)
    result["_exact_pop"] = result["_exact_pop"].fillna(0.0)
    result["level_of_service"] = np.where(
        result["_wpop"].to_numpy() > 0, result["_weighted_los"] / result["_wpop"].replace(0, np.nan), np.nan
    )
    result = result.rename(columns={"_exact_pop": "_h3_fallback_population"})
    return result[["_geo_idx", "level_of_service", "_h3_fallback_population"]]
