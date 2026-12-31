"""Shared constants and helpers of the pipeline."""
from __future__ import annotations

from pathlib import Path
from typing import Optional
import geopandas as gpd
import h3
import numpy as np
import pandas as pd
import polars as pl
import shapely
import re as _re_bs


def _h3_cell_centroids(h3_cells: pd.Series | np.ndarray) -> np.ndarray:
    """Cell centres as shapely points (EPSG:4326); h3ronpy when installed."""
    cells = pd.Series(h3_cells).astype(str) if not isinstance(h3_cells, pd.Series) else h3_cells.astype(str)
    try:
        import warnings

        import h3ronpy
        import h3ronpy.vector as h3ronpy_vector
        import pyarrow as pa

        wkb = h3ronpy_vector.cells_to_wkb_points(h3ronpy.cells_parse(pa.array(cells)))
        with warnings.catch_warnings():
            # h3ronpy returns geoarrow.wkb, which polars stores as binary with a warning.
            warnings.simplefilter("ignore", UserWarning)
            return shapely.from_wkb(pl.Series(wkb).to_numpy())
    except ImportError:
        lats_lngs = [h3.cell_to_latlng(cell) for cell in cells]
        return shapely.points([(lng, lat) for lat, lng in lats_lngs])

# Census count column; `population` on the map is derived from it or from WorldPop.
CENSUS_RESIDENTS_COLUMN = "census_residents"

# Checked in order; `lodes_wac_*` is the USA source.
WORKPLACES_COLUMN_CANDIDATES: tuple[str, ...] = (
    "lodes_wac_workplaces",
    "workplaces_total",
    "total_workplaces",
    "workplaces",
)


# Column prefixes that mark census data, for all countries.
CENSUS_COLUMN_PREFIXES: tuple[str, ...] = (
    "dhc_", "acs5_", "acs3_", "acs1_", "lodes_wac_", "lodes_rac_", "lodes_",
    "inegi_", "ine_cl_", "ine_", "cbs_", "eustat_", "statcan_", "moi_",
    "estadisticaad_", "destatis_", "ba_", "usrc_", "ushs_",
    "cbscommute_", "inegimov_",  # CBS commute, INEGI mobility
    # `_add_worldpop_gapfill` output, re-derived on every run.
    "worldpop_",
    "gba_",  # GlobalBuildingAtlas columns
)


def _restore_population_prefix(gdf: gpd.GeoDataFrame, prefix: str) -> gpd.GeoDataFrame:
    """Rename a loader's bare `population` to `<prefix>_population` (bare is WorldPop's).

    Args:
        gdf: A loader's result.
        prefix: Source prefix, without underscore.

    Returns:
        `gdf` with the column renamed when possible.
    """
    if "population" in gdf.columns and f"{prefix}_population" not in gdf.columns:
        gdf = gdf.rename(columns={"population": f"{prefix}_population"})
    return gdf


DEVELOPMENT_H3_RESOLUTION = 9


def _census_population_column(gdf: pd.DataFrame) -> Optional[str]:
    """Census population column, never WorldPop; None when there is none."""
    # The Zensus grid replaced `population` (Germany): it is then the census figure.
    if "population_worldpop" in gdf.columns:
        return "population"
    for prefix in CENSUS_COLUMN_PREFIXES:
        if prefix == "worldpop_":
            continue
        col = f"{prefix}population"
        if col in gdf.columns:
            return col
    return None


# Polars expressions used by the grid preparation.


def _nan_or_null(col: str) -> pl.Expr:
    """True where `col` is null or NaN."""
    return pl.col(col).is_null() | pl.col(col).is_nan()


# Coarse to fine census levels of the USA map polygons.
MAP_CENSUS_LEVELS: tuple[str, ...] = ("county", "tract", "blockgroup", "block")


def _usa_map_census_loader(aoi: gpd.GeoDataFrame, states: list, level: str, cache_dir: Path) -> gpd.GeoDataFrame:
    """USA map polygons: decennial DHC for blocks (or when ACS is skipped), else ACS5.

    Args:
        aoi: Study area.
        states: State list.
        level: Census level.
        cache_dir: Loader cache folder.

    Returns:
        Polygons with the source's columns.

    Raises:
        AssertionError: The level is not native to the source.
    """
    from pycensus.clients.us_census import acs5, dhc

    from_dhc = level == "block" or "acs5" in _CENSUS_SKIP  # ACS not chosen: DHC gives every level
    if from_dhc:
        gdf = dhc.load(aoi=aoi, states=states, level=level, cache_dir=str(cache_dir))
    else:
        gdf = acs5.load(aoi=aoi, states=states, level=level, cache_dir=str(cache_dir))
    # Each level must be native to its source.
    assert gdf.attrs.get("native_level"), (
        f"USA map census loader fetched '{level}' from a non-native source -- "
        "this should always be a level that source natively publishes."
    )
    gdf = _restore_population_prefix(gdf, "dhc" if from_dhc else "acs5")
    return gdf


# Name parts that mark a column as intensive (never split).
_CENSUS_RATE_SUBSTRINGS = ("mean", "median", "rate", "ratio", "share", "density")

# Intensive columns without a rate word in the name; filled from schemas and loaders.
_RATE_COLUMNS: set = set()


def _is_rate_col(col: str) -> bool:
    """Whether `col` is resampled as a rate: the schema decides, else the name."""
    from pycensus import resample

    known = resample.is_count(col)
    if known is not None:
        return not known
    return col in _RATE_COLUMNS or col.endswith("_resolution") or any(s in col.lower() for s in _CENSUS_RATE_SUBSTRINGS)
_BUILDING_STOCK_RE = _re_bs.compile(r"(catastro_(buildings|building_units|dwellings|footprint_m2_total|floor_area_m2_total)$|buildingCount$|"
                                r"buildingsBuilt|builtFloorArea$|buildingFootprintArea$|floor_area_m2_total$|footprint_m2_total$)")


def _is_building_stock_col(col: object) -> bool:
    """Whether `col` counts buildings, dwellings or floor area."""
    return isinstance(col, str) and not _is_rate_col(col) and bool(_BUILDING_STOCK_RE.search(col))

# ACS variables kept, extended below with the whole schema.
ACS_KEEP_COLUMNS = {
    "acs5_population",
    "acs5_households",
    "acs5_householdsRenter",
    "acs5_householdsOwner",  # B25003_002
    "acs5_medianHouseholdIncome",  # B19013_001, rate
    "acs5_incomeMeanCapita",  # B19301_001, per capita
    "acs5_povertyBelow100",
    "acs5_povertyPopulation",
    # Employment (B23025).
    "acs5_population16plus",
    "acs5_laborForce",
    "acs5_unemployedResidents",
    # Commute mode (B08301), global schema names.
    "acs5_workers",
    "acs5_publicTransportCommuters",
    "acs5_carCommuters",
    "acs5_walkCommuters",
    "acs5_bikeCommuters",
    "acs5_vehiclesHouseholds0",
    # Rent burden (B25070, >=30% of income).
    "acs5_rentBurdened",
    "acs5_rentBurdenPopulation",
    "acs5_rentMedianGross",  # B25064_001, rate
    # Educational attainment (B15003, population 25+).
    "acs5_population25plus",
    "acs5_educationBachelorsPlus",
    "acs5_educationLessThanHs",
    "acs5_educationHighSchool",
    "acs5_educationSomeCollege",
    # Household size, nativity, commute, age.
    "acs5_householdSizeMean",  # B25010_001, rate
    "acs5_foreignBornPopulation",  # B05002
    "acs5_commutersNotWorkingFromHome",  # B08303_001, a count of workers
    "acs5_medianAge",  # B01002, rate
}


# ACS5 counts stop at blockgroup: spread them over DHC blocks by DHC population (`_interpolated` suffix).
# Rates are not interpolated.
ACS_COUNT_FIELDS_FOR_INTERPOLATION = {
    "acs5_population",
    "acs5_households",
    "acs5_householdsRenter",
    "acs5_householdsOwner",
    "acs5_povertyBelow100",
    "acs5_povertyPopulation",
    "acs5_population16plus",
    "acs5_laborForce",
    "acs5_unemployedResidents",
    "acs5_workers",
    "acs5_publicTransportCommuters",
    "acs5_carCommuters",
    "acs5_walkCommuters",
    "acs5_bikeCommuters",
    "acs5_vehiclesHouseholds0",
    "acs5_rentBurdened",
    "acs5_rentBurdenPopulation",
    "acs5_population25plus",
    "acs5_educationBachelorsPlus",
    "acs5_educationLessThanHs",
    "acs5_educationHighSchool",
    "acs5_educationSomeCollege",
    "acs5_foreignBornPopulation",
}

# Kept columns of the interpolated join.
ACS_INTERPOLATED_KEEP_COLUMNS = {f"{c}_interpolated" for c in ACS_COUNT_FIELDS_FOR_INTERPOLATION}


def _schema_columns(country: str, source: str, prefix: str) -> set:
    """All features of a pycensus source schema, prefixed."""
    from pycensus.naming import source_features

    return {prefix + e["feature_name"] for e in source_features(country, source)}


# All census columns of the source are offered.
ACS_KEEP_COLUMNS = set(ACS_KEEP_COLUMNS) | _schema_columns("usa", "acs5", "acs5_")


def _interpolate_acs_to_dhc_blocks(
    acs_gdf: gpd.GeoDataFrame,
    block_gdf: gpd.GeoDataFrame,
    count_fields: set = ACS_COUNT_FIELDS_FOR_INTERPOLATION,
) -> gpd.GeoDataFrame:
    """Spread ACS5 blockgroup counts over DHC blocks by block population share.

    Args:
        acs_gdf: ACS5 blockgroups with `acs5_*` columns.
        block_gdf: DHC blocks with `GEOID` and `dhc_population`.
        count_fields: Count columns to spread; rates are not.

    Returns:
        Blocks with one `<field>_interpolated` column each, NaN outside any blockgroup.
    """
    block_gdf = block_gdf.reset_index(drop=True)
    fields = [f for f in count_fields if f in acs_gdf.columns]
    out = gpd.GeoDataFrame(
        {"GEOID": block_gdf["GEOID"].to_numpy()}, geometry=block_gdf.geometry.to_numpy(), crs=block_gdf.crs
    )
    if not fields or acs_gdf.empty or block_gdf.empty:
        for field in fields:
            out[f"{field}_interpolated"] = np.nan
        return out

    block_pop = pd.to_numeric(block_gdf["dhc_population"], errors="coerce").fillna(0.0).to_numpy()
    acs_proj = acs_gdf.to_crs(block_gdf.crs) if acs_gdf.crs != block_gdf.crs else acs_gdf
    acs_proj = acs_proj.reset_index(drop=True)
    block_centroids = gpd.GeoDataFrame(geometry=block_gdf.geometry.centroid, crs=block_gdf.crs)

    joined = gpd.sjoin(block_centroids, acs_proj, how="left", predicate="within")
    bg_row = joined["index_right"].to_numpy()
    # First match per block.
    joined = joined[~joined.index.duplicated(keep="first")]
    bg_row = joined.reindex(range(len(block_gdf)))["index_right"].to_numpy()

    valid = ~np.isnan(bg_row)
    block_idx = np.where(valid)[0]
    bg_row_valid = bg_row[valid].astype(int)

    bg_pop_sum = pd.Series(block_pop[block_idx]).groupby(bg_row_valid).transform("sum").to_numpy()
    n_in_bg = pd.Series(bg_row_valid).groupby(bg_row_valid).transform("size").to_numpy()
    share = np.where(
        bg_pop_sum > 0, block_pop[block_idx] / np.where(bg_pop_sum > 0, bg_pop_sum, 1.0), 1.0 / n_in_bg
    )

    for field in fields:
        col_values = pd.to_numeric(acs_proj[field], errors="coerce").to_numpy()[bg_row_valid]
        values = np.full(len(block_gdf), np.nan)
        values[block_idx] = col_values * share
        out[f"{field}_interpolated"] = values

    return out


US_RELIGION_KEEP_COLUMNS = set()  # filled from the pycensus schema


def _us_religion_loader(aoi: gpd.GeoDataFrame, states: list, level: str, cache_dir: Path) -> gpd.GeoDataFrame:
    """County polygons with the 2020 U.S. Religion Census (`usrc_*`).

    Args:
        aoi: Study area.
        states: State list.
        level: Ignored.
        cache_dir: Cache folder.

    Returns:
        Counties.
    """
    from pycensus.clients.us_census import acs5
    from pycensus.society.ethnocultural.regions.usa.religion_census import load_county_religion

    counties = acs5.load(aoi=aoi, states=list(states) if states else None, level="county", cache_dir=str(cache_dir))[["GEOID", "geometry"]]
    rel = load_county_religion(data_dir=str(Path(cache_dir) / "usa_religion"))
    return counties.merge(rel, on="GEOID", how="left")


US_HOUSING_KEEP_COLUMNS = set()  # filled from the pycensus schema
US_PRECINCT_ELECTION_KEEP: set = set()


def _us_precinct_elections_loader(aoi: gpd.GeoDataFrame, states: list, level: str, cache_dir: Path) -> gpd.GeoDataFrame:
    """2020 tracts with precinct elections (2024 president, 2022 governor, latest mayor).

    Args:
        aoi: Study area.
        states: State list.
        level: Ignored.
        cache_dir: Cache folder.

    Returns:
        Tracts.
    """
    from pycensus.clients.us_census import acs5
    from pycensus.society.elections.regions.usa.precincts import load as load_prec

    tracts = acs5.load(aoi=aoi, states=list(states) if states else None, level="tract", cache_dir=str(cache_dir))[["GEOID", "geometry"]]
    fips = {str(g)[:2] for g in tracts["GEOID"]}
    city = "boston" if "25" in fips else "san_francisco" if "06" in fips else None
    if city is None:
        return tracts
    # City precinct files cover people inside the city: a tract takes them only if mostly inside.
    from pycensus.society.elections.regions.usa.precincts.loader import city_footprint

    try:
        foot = city_footprint(city, cache_dir=str(cache_dir)).to_crs(tracts.crs)
        a = tracts.geometry.area
        in_city = (tracts.geometry.intersection(foot.geometry.iloc[0]).area / a.where(a > 0)).fillna(0.0).to_numpy() >= 0.5
    except Exception as exc:  # footprint unavailable: use the city files
        print(f"[pipeline] city precinct footprint unavailable ({exc}); using the city files for every tract")
        in_city = np.ones(len(tracts), bool)
    if not in_city.any():
        city = None
    if city is None:
        return tracts
    for scope in ("national", "state", "municipal"):
        try:
            t = load_prec(city, scope, level="tract", census_geometry={"tract": tracts, "blockgroup": tracts})
            cols = _election_columns(t, US_PRECINCT_ELECTION_KEEP)
            _RATE_COLUMNS.update(c for c in cols if not c.endswith("_total_votes"))
            keep = set(tracts.loc[in_city, "GEOID"].astype(str))
            tt = t.reset_index()[["GEOID", *cols]] if "GEOID" not in t.columns else t[["GEOID", *cols]]
            tracts = tracts.merge(tt[tt["GEOID"].astype(str).isin(keep)], on="GEOID", how="left")
        except Exception as exc:  # pragma: no cover - network/data availability varies
            print(f"[pipeline] skipping US precinct election {scope}: {exc}")
    # Elsewhere: 2024 president from the NYT precinct map.
    try:
        tracts = _us_national_nyt_fill(tracts, aoi, states, cache_dir)
    except Exception as exc:  # pragma: no cover - network/data availability varies
        print(f"[pipeline] skipping NYT 2024 precinct fill: {exc}")
    return tracts


def _us_national_nyt_fill(tracts: gpd.GeoDataFrame, aoi: gpd.GeoDataFrame, states: list, cache_dir: Path) -> gpd.GeoDataFrame:
    """Fill tracts without a 2024 presidential value from the NYT precinct map.

    Args:
        tracts: Tracts with `GEOID`.
        aoi: Study area.
        states: State list.
        cache_dir: Cache folder.

    Returns:
        Tracts.
    """
    from pycensus.society.elections.regions.usa.precincts import nyt2024

    tag = "elec_national_2024"
    have = f"{tag}_left_share"
    if have in tracts.columns and tracts[have].notna().all():
        return tracts
    from pycensus.clients.us_census import dhc

    miss = tracts[have].isna() if have in tracts.columns else pd.Series(True, index=tracts.index)
    want = set(tracts.loc[miss, "GEOID"].astype(str))
    # Votes are spread over blocks by population, then summed to tracts.
    blocks = dhc.load(aoi=aoi, states=list(states) if states else None, level="block", cache_dir=str(cache_dir))
    pc = next((c for c in ("dhc_population", "population") if c in blocks.columns), None)
    if pc is None:
        return tracts
    blocks = blocks[blocks["GEOID"].astype(str).str[:11].isin(want)][["GEOID", pc, "geometry"]].rename(columns={pc: "population"})
    parts = []
    for fips in sorted({str(g)[:2] for g in blocks["GEOID"]}):
        sub = blocks[blocks["GEOID"].astype(str).str[:2] == fips].reset_index(drop=True)
        prec = nyt2024.load_state_precincts(fips, cache_dir=str(Path(cache_dir) / "elections"))
        v = nyt2024.allocate_to_polygons(gpd.GeoDataFrame(sub, geometry="geometry", crs=blocks.crs), prec, pop_col="population")
        if v is None:
            continue
        v.index = sub["GEOID"].astype(str).str[:11].to_numpy()
        parts.append(v.groupby(level=0).sum(min_count=1))
    if not parts:
        return tracts
    v = pd.concat(parts)
    tot = v["votes_total"].where(v["votes_total"] > 0)
    fill = pd.DataFrame({f"{tag}_total_votes": v["votes_total"], f"{tag}_left_share": v["votes_dem"] / tot, f"{tag}_right_share": v["votes_rep"] / tot,
                         f"{tag}_other_share": (v["votes_total"] - v["votes_dem"] - v["votes_rep"]).clip(lower=0) / tot,
                         f"{tag}_party_democrat_share": v["votes_dem"] / tot, f"{tag}_party_republican_share": v["votes_rep"] / tot,
                         f"{tag}_party_other_share": (v["votes_total"] - v["votes_dem"] - v["votes_rep"]).clip(lower=0) / tot})
    for c in fill.columns:
        new = tracts["GEOID"].map(fill[c])
        tracts[c] = tracts[c].fillna(new) if c in tracts.columns else new
        US_PRECINCT_ELECTION_KEEP.add(c)
        if not c.endswith("_total_votes"):
            _RATE_COLUMNS.add(c)
    print(f"[pipeline] NYT 2024 precinct fill: {int(fill[f'{tag}_left_share'].notna().sum())} tracts outside the city precinct files")
    return tracts


def _us_housing_loader(aoi: gpd.GeoDataFrame, states: list, level: str, cache_dir: Path) -> gpd.GeoDataFrame:
    """2020 tracts with home value, rent, tenure, FHFA index and HUD rents (`ushs_*`).

    Args:
        aoi: Study area.
        states: State list.
        level: Ignored.
        cache_dir: Cache folder.

    Returns:
        Tracts.
    """
    import us as _us
    from pycensus.clients.us_census import acs5
    from pycensus.land.housing.regions.usa.housing import load_tract_housing

    tracts = acs5.load(aoi=aoi, states=list(states) if states else None, level="tract", cache_dir=str(cache_dir))[["GEOID", "geometry"]]
    frames = []
    for fips in sorted({str(g)[:2] for g in tracts["GEOID"]}):
        st = _us.states.lookup(fips)
        h = load_tract_housing(fips, st.abbr if st else "", str(Path(cache_dir) / "usa_housing"))
        frames.append(h.reset_index() if "GEOID" not in h.columns else h)
    housing = pd.concat(frames, ignore_index=True)
    housing = housing.rename(columns={c: f"ushs_{c}" for c in housing.columns if c != "GEOID"})
    return tracts.merge(housing, on="GEOID", how="left")


US_LAST_ELECTION_COLUMNS = {"2024_president_total_votes", "2024_president_democrat_share", "2024_president_republican_share"}


def _us_last_election_loader(aoi: gpd.GeoDataFrame, states: list, level: str, cache_dir: Path) -> gpd.GeoDataFrame:
    """County polygons with the 2024 presidential votes and shares (0-1).

    Args:
        aoi: Study area.
        states: State list.
        level: Ignored.
        cache_dir: Cache folder.

    Returns:
        Counties, empty when there are no votes.
    """
    import us as _us
    from pycensus.clients.us_census import acs5
    from pycensus.society.elections.regions.usa import medsl as elections

    counties = acs5.load(aoi=aoi, states=list(states) if states else None, level="county", cache_dir=str(cache_dir))[["GEOID", "geometry"]]
    frames = []
    for fips in sorted({str(g)[:2] for g in counties["GEOID"]}):
        st = _us.states.lookup(fips)
        votes = elections.load("president", 2024, "county", state_fips=fips, state_abbr=st.abbr if st else None, cache_dir=str(cache_dir))
        if votes.empty:
            continue
        party_col = next((c for c in ("party", "party_simplified") if c in votes.columns), None)
        total = votes.groupby("GEOID")["votes"].sum()
        out = pd.DataFrame({"GEOID": total.index.astype(str), "2024_president_total_votes": total.to_numpy(dtype=float)})
        for party in ("democrat", "republican"):
            pv = votes[votes[party_col].astype(str).str.lower() == party].groupby("GEOID")["votes"].sum() if party_col else pd.Series(dtype=float)
            out[f"2024_president_{party}_share"] = (out["GEOID"].map(pv) / total.reindex(out["GEOID"]).to_numpy()).fillna(0.0).to_numpy()
        frames.append(out)
    if not frames:
        return gpd.GeoDataFrame(columns=["GEOID", "geometry"], geometry="geometry", crs=4326)
    return counties.merge(pd.concat(frames, ignore_index=True), on="GEOID", how="left")


def _acs_interpolated_census_loader(aoi: gpd.GeoDataFrame, states: list, level: str, cache_dir: Path) -> gpd.GeoDataFrame:
    """ACS5 blockgroup counts on DHC blocks.

    Args:
        aoi: Study area.
        states: State list.
        level: Ignored, always blocks.
        cache_dir: Cache folder.

    Returns:
        Blocks, empty when a source is empty.

    Raises:
        AssertionError: A fetch was not at its native level.
    """
    from pycensus.clients.us_census import acs5, dhc

    states_arg = list(states) if states else None
    acs_gdf = acs5.load(aoi=aoi, states=states_arg, level="blockgroup", cache_dir=str(cache_dir))
    block_gdf = dhc.load(aoi=aoi, states=states_arg, level="block", cache_dir=str(cache_dir))
    # Both fetches must be native.
    if not acs_gdf.empty:
        assert acs_gdf.attrs.get("native_level"), "ACS5 blockgroup fetch was not native."
    if not block_gdf.empty:
        assert block_gdf.attrs.get("native_level"), "DHC block fetch was not native."
    if acs_gdf.empty or block_gdf.empty:
        return gpd.GeoDataFrame(columns=["GEOID", "geometry"], geometry="geometry", crs=4326)
    acs_gdf = _restore_population_prefix(acs_gdf, "acs5")
    block_gdf = _restore_population_prefix(block_gdf, "dhc")
    return _interpolate_acs_to_dhc_blocks(acs_gdf, block_gdf)


def _scatter_by_cell(h3_row: np.ndarray, pair_values: np.ndarray, n_cells: int, rate: bool) -> np.ndarray:
    """Per-cell value from (cell, value) pairs.

    Args:
        h3_row: Cell row of each pair.
        pair_values: Value of each pair.
        n_cells: Number of cells.
        rate: Keep the last value instead of summing.

    Returns:
        Array of length `n_cells`, NaN where no value.
    """
    out = np.full(n_cells, np.nan)
    ok = ~np.isnan(pair_values)
    if rate:
        out[h3_row[ok]] = pair_values[ok]  # the last assigned value wins
        return out
    from geohierarchy._backend import array_module, to_numpy

    xp = array_module(len(h3_row))
    cells = xp.asarray(h3_row)
    summed = to_numpy(xp.bincount(cells, weights=xp.asarray(np.where(ok, pair_values, 0.0)), minlength=n_cells))
    seen = to_numpy(xp.bincount(cells, weights=xp.asarray(ok.astype(np.float64)), minlength=n_cells)) > 0
    return np.where(seen, summed, np.nan)
# Census sources left out (`CityConfig.census_skip`).
_CENSUS_SKIP: set = set()


_H3_POP_LEVELS: list = []  # (source prefix, level, total) of each joined population
_CROP_CTX: dict = {}  # country and cache folder, for the AOI crop


def _is_activity_column(keep_col: str, prefix: str) -> bool:
    """Whether a joined column counts people or workplaces."""
    base = keep_col[len(prefix):] if prefix and keep_col.startswith(prefix) else keep_col
    return base in ("population", "totalPopulation") or keep_col in WORKPLACES_COLUMN_CANDIDATES or keep_col.endswith(("Workplaces", "_workplaces_total", "workplaces"))


# Loader name to its `pycensus.census.sources` key.
LOADER_SOURCE = {
    "_acs_interpolated_census_loader": "acs5", "_us_religion_loader": "religion", "_us_housing_loader": "housing_history",
    "_us_precinct_elections_loader": "elections_precinct", "_us_last_election_loader": "elections_county",
    "_imeplan_eod_loader": "imeplan_eod", "_eustat_municipal_loader": "eustat_municipal", "_donostia_pmus_loader": "donostia_pmus",
    "_em_capv_loader": "em_capv", "_israel_commute_loader": "cbs_commute", "_toronto_profile_loader": "toronto_profiles",
    "_taipei_mode_use_loader": "taipei_mode", "_chile_manzana_loader": "ine_manzana", "_chile_casen_census_loader": "casen",
    "_chile_sii_census_loader": "sii", "_hamburg_elections_loader": "hamburg_elections", "_mid_hamburg_loader": "mid_hamburg",
    "_germany_census_loader": "destatis",
}


def _election_columns(df: pd.DataFrame, keep: set) -> list:
    """Election columns worth mapping, also added to `keep`."""
    cols = [c for c in df.columns if c.startswith("elec_") and (c.endswith(("_total_votes", "_turnout_rate", "_left_share", "_right_share", "_other_share"))
                                                              or ("_party_" in c and c.endswith("_share")))]
    keep.update(cols)
    return cols


def _merge_elections(gdf: gpd.GeoDataFrame, t: pd.DataFrame, keep: set, prefix: str) -> gpd.GeoDataFrame:
    """Merge election columns by GEOID as `<prefix>elec_*`.

    Args:
        gdf: Polygons.
        t: Election table.
        keep: Kept column names, filled in place.
        prefix: Source prefix.

    Returns:
        Merged polygons.
    """
    if "GEOID" not in t.columns:
        t = t.reset_index()
    cols = _election_columns(t, set())
    ren = {c: prefix + c for c in cols}
    keep.update(ren.values())
    _RATE_COLUMNS.update(c for c in cols if not c.endswith("_total_votes"))
    _RATE_COLUMNS.update(v for k, v in ren.items() if not k.endswith("_total_votes"))
    return gdf.merge(t[["GEOID", *cols]].rename(columns=ren), on="GEOID", how="left")


# Workplaces at the workplace (LODES WAC total only).
LODES_KEEP_COLUMNS = {"lodes_wac_workplaces"}

# Finest LODES level used: blockgroup.
LODES_LEVELS: tuple[str, ...] = ("blockgroup", "tract", "county")


def _merge_keep_both(result: pd.DataFrame, other: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Left merge by GEOID; a clashing column of `other` is renamed `<prefix><name>`.

    Args:
        result: Base table.
        other: Table to add.
        prefix: Prefix for clashes.

    Returns:
        Merged table.
    """
    clash = [c for c in other.columns if c in result.columns and c not in ("GEOID", "geometry")]
    return result.merge(other.rename(columns={c: f"{prefix}{c}" for c in clash}), on="GEOID", how="left")
_LAST_LEVEL_SOURCES: dict = {}


def _built_fractions(geoms: gpd.GeoSeries, aoi_union: shapely.Geometry, max_edge_km2: float = 3000.0) -> tuple[np.ndarray, np.ndarray]:
    """Share of each unit's built area inside the AOI, for residents and for workplaces.

    Units cut by the AOI edge are weighed by building floor area; by land area without buildings.

    Args:
        geoms: Unit polygons.
        aoi_union: AOI polygon in the same CRS.
        max_edge_km2: Above this area of edge units (km2) buildings are not loaded.

    Returns:
        (residents' fraction, workplaces' fraction), each 0-1.
    """
    g = gpd.GeoSeries(geoms.to_numpy(), crs=geoms.crs)
    inside = g.within(aoi_union).to_numpy()
    edge = (~inside) & g.intersects(aoi_union).to_numpy()
    fr_area = np.where(inside, 1.0, 0.0)
    if edge.any():
        utm = g.iloc[np.flatnonzero(edge)[:1]].estimate_utm_crs()
        ge = g[edge]
        a_all = ge.to_crs(utm).area.to_numpy()
        a_in = ge.intersection(aoi_union).to_crs(utm).area.to_numpy()
        fr_area[np.flatnonzero(edge)] = np.where(a_all > 0, a_in / np.where(a_all > 0, a_all, 1.0), 0.0)
    fr_res, fr_non = fr_area.copy(), fr_area.copy()
    if edge.any() and _CROP_CTX.get("country") and float(a_all.sum()) / 1e6 <= max_edge_km2:
        try:
            from pygeofeatures import buildings

            union = gpd.GeoDataFrame(geometry=[ge.union_all()], crs=g.crs)
            b = buildings.load_buildings(_CROP_CTX["country"], union, cache_dir=_CROP_CTX.get("cache_dir"))
            if len(b):
                ba = pd.to_numeric(b["built_area_m2"], errors="coerce").fillna(0.0).to_numpy()
                rules = buildings.USE_CLASS_RULES
                w_res = ba * b["use_class"].map(lambda u: bool(rules.get(u, {}).get("residents", True))).to_numpy()
                w_non = ba * b["use_class"].map(lambda u: bool(rules.get(u, {}).get("workplaces", True))).to_numpy()
                pts = gpd.GeoDataFrame({"wr": w_res, "wn": w_non}, geometry=b.geometry.centroid.to_numpy(), crs=b.crs).to_crs(g.crs)
                pts["_in"] = pts.geometry.within(aoi_union).to_numpy()
                eu = gpd.GeoDataFrame({"_e": np.flatnonzero(edge)}, geometry=ge.to_numpy(), crs=g.crs)
                j = gpd.sjoin(pts, eu, how="inner", predicate="within")
                for w, out in (("wr", fr_res), ("wn", fr_non)):
                    tot = j.groupby("_e")[w].sum()
                    ins = j[w].where(j["_in"], 0.0).groupby(j["_e"]).sum()
                    for e, t in tot.items():
                        if t > 0:
                            out[int(e)] = ins.get(e, 0.0) / t
        except Exception as exc:  # no buildings: keep the area share
            print(f"[pipeline] built-area crop unavailable ({type(exc).__name__}: {str(exc)[:120]}); area share kept for units cut by the AOI edge")
    return np.clip(fr_res, 0.0, 1.0), np.clip(fr_non, 0.0, 1.0)
