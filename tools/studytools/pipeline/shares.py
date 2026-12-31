"""Share and rate columns and the census metadata file."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional
import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl


# Columns are bare where `_rename_canonical_columns` renames them, else `acs5_`-prefixed.
# Variables of `_run_regressions_and_anovas`: candidate columns (0-1) per variable, the first present wins.
EQUITY_VAR_CANDIDATES: dict[str, list[str]] = {
    # USA
    "car_free_share": ["acs_car_free_rate", "cbs_no_vehicle_rate"],
    "renter_share": ["acs_renter_rate", "statcan_renter_rate", "cbs_renter_rate", "renter_rate"],
    "poverty_share": ["acs_poverty_rate", "casen_poverty_rate"],
    "rent_burden_share": ["acs_rent_burden_rate"],
    # Germany, Canada, Israel, Spain and Andorra (Taiwan: `moi_ethnoculturalMinority_share`)
    "foreign_born_share": ["foreign_born_share"],
    "owner_share": ["statcan_owner_rate", "cbs_owner_rate", "owner_rate"],
    "ethnoculturalMinority_share": ["ethnoculturalMinority_share", "moi_ethnoculturalMinority_share"],
}

# total-commuter transit mode share
TRANSIT_VAR_CANDIDATES: list[str] = ["transit_share"]

# Median household income; Israel only has median wages (per worker), used last; Spain has none.
INCOME_VAR_CANDIDATES: list[str] = [
    "medianHouseholdIncome",
    "cbs_selfEmployedMedianAnnualWage",
    "cbs_employeesMedianAnnualWage",
]


def _first_present_column(gdf: gpd.GeoDataFrame, candidates: list[str]) -> Optional[str]:
    """The first of `candidates` that's an actual column on `gdf`, or `None`."""
    for col in candidates:
        if col in gdf.columns:
            return col
    return None

# Share columns added by `_add_share_columns`: candidate (numerator, denominator) pairs, the first present is used.
# A name drops its country prefix only if the numerator is a `global_schema.json` field.
def _share_pair_ok(total: int, num: str, den: str) -> bool:
    """True if the numerator has data and does not exceed the denominator in total; `total(col)` = column sum."""
    try:
        n, d = float(total(num)), float(total(den))
    except Exception:  # noqa: BLE001
        return True
    return n > 0 and d > 0 and n <= 1.05 * d


def _pd_total(gdf: gpd.GeoDataFrame) -> Callable[[str], float]:
    """A function giving the sum of a column of `gdf`."""
    return lambda c: pd.to_numeric(gdf[c], errors="coerce").sum()


SHARE_COLUMNS: dict[str, list[tuple[str, str]]] = {
    # -- housing / tenure (no canonical numerator -- stay prefixed) --
    "acs_renter_rate": [("acs5_householdsRenter", "households")],
    "acs_owner_rate": [("acs5_householdsOwner", "households")],
    "acs_rent_burden_rate": [("acs5_rentBurdened", "acs5_rentBurdenPopulation")],
    "acs_car_free_rate": [("acs5_vehiclesHouseholds0", "households")],
    # -- income / poverty (no canonical numerator -- stay prefixed) --
    "acs_poverty_rate": [("acs5_povertyBelow100", "povertyPopulation")],
    # employment (US over 16+, Mexico 18+)
    "labor_force_rate": [
        ("laborForce", "acs5_population16plus"),
        ("eustat_laborForce", "eustat_population16plus"),  # same-source pairs before mixed ones
        ("laborForce", "adultPopulation"),
    ],
    "unemployment_rate": [("unemployedResidents", "laborForce"), ("eustat_unemployedResidents", "eustat_laborForce")],
    "employment_rate": [("employedResidents", "laborForce"), ("eustat_employedResidents", "eustat_laborForce")],
    # commuters by residence: modes over all commuters
    "acs_worker_rate": [("acs5_workers", "acs5_population")],
    # Canada's commuter total is `statcan_commuteTotalPopulation`
    "transit_share": [
        ("publicTransportCommuters", "acs5_workers"),
        ("publicTransportCommuters", "statcan_commuteTotalPopulation"),
    ],
    "car_commute_share": [
        ("carCommuters", "acs5_workers"),
        ("carCommuters", "statcan_commuteTotalPopulation"),
    ],
    "walk_commute_share": [
        ("walkCommuters", "acs5_workers"),
        ("walkCommuters", "statcan_commuteTotalPopulation"),
    ],
    "bike_commute_share": [
        ("bikeCommuters", "acs5_workers"),
        ("bikeCommuters", "statcan_commuteTotalPopulation"),
    ],
    # Germany commuting (BA Pendlerstatistik), over workplaces at workplace
    "commuter_in_share": [("ba_pendler_einpendler", "ba_workplaces")],
    "local_worker_share": [("ba_pendler_sameGemeindeWorkers", "ba_workplaces")],
    # -- education (no canonical numerator -- stay prefixed) --
    "acs_bachelors_rate": [("acs5_educationBachelorsPlus", "acs5_population25plus")],
    "acs_less_than_hs_rate": [("acs5_educationLessThanHs", "acs5_population25plus")],
    "acs_high_school_rate": [("acs5_educationHighSchool", "acs5_population25plus")],
    "acs_some_college_rate": [("acs5_educationSomeCollege", "acs5_population25plus")],
    # education, Canada (Ontario only)
    "education_primary_or_less_share": [("educationPrimaryOrLessPopulation", "statcan_educationTotalPopulation")],
    "education_secondary_share": [("educationSecondaryPopulation", "statcan_educationTotalPopulation")],
    "education_university_share": [("educationUniversityPopulation", "statcan_educationTotalPopulation")],
    "education_other_tertiary_share": [("educationOtherTertiaryPopulation", "statcan_educationTotalPopulation")],
    # nativity: each country's own population column is a candidate denominator
    "foreign_born_share": [
        ("foreignBornPopulation", "acs5_population"),
        ("foreignBornPopulation", "ine_population"),
        ("foreignBornPopulation", "statcan_population"),
        ("foreignBornPopulation", "destatis_population"),
        ("foreignBornPopulation", "estadisticaad_population"),
        ("foreignBornPopulation", "cbs_population"),
    ],
    # Eustat municipal indicators (Gipuzkoa), over ine_population
    "eustat_establishments_rate": [("eustat_establishments", "ine_population")],
    "eustat_birth_rate_2021_2025": [("eustat_birthsPeriod2021_2025", "ine_population")],
    "eustat_death_rate_2021_2025": [("eustat_deathsPeriod2021_2025", "ine_population")],
    # tenure, Canada
    "statcan_renter_rate": [("statcan_renterHouseholds", "households")],
    "statcan_owner_rate": [("statcan_ownerHouseholds", "households")],
    # global columns give country-neutral rate names
    "renter_rate": [("renterHouseholds", "households")],
    "owner_rate": [("ownerHouseholds", "households")],
    # minority ethnicity, Taiwan (not a global field)
    "moi_ethnoculturalMinority_share": [("moi_ethnoculturalMinority", "moi_population")],
    # race (DHC): the five categories sum to ~1; hispanic is ethnicity and overlaps them
    "dhc_white_share": [("dhc_whitePopulation", "dhc_population")],
    "dhc_black_share": [("dhc_blackPopulation", "dhc_population")],
    "dhc_asian_share": [("dhc_asianPopulation", "dhc_population")],
    "dhc_native_share": [("dhc_nativePopulation", "dhc_population")],
    "dhc_other_race_share": [("dhc_otherRacePopulation", "dhc_population")],
    "dhc_hispanic_share": [("dhc_hispanicPopulation", "dhc_population")],
    # DHC's published non-white total
    "dhc_nonwhite_share": [("dhc_nonwhitePopulation", "dhc_population")],
    # working age (18-64)
    "dhc_working_age_share": [("dhc_age18to64Population", "dhc_population")],
    # gender and age, each over its own source's population
    "female_share": [
        ("femalePopulation", "dhc_population"),
        ("femalePopulation", "inegi_population"),
        ("femalePopulation", "ine_population"),
        ("femalePopulation", "ine_cl_population"),
        ("femalePopulation", "moi_population"),
        ("femalePopulation", "destatis_population"),
    ],
    "male_share": [
        ("malePopulation", "dhc_population"),
        ("malePopulation", "inegi_population"),
        ("malePopulation", "ine_population"),
        ("malePopulation", "ine_cl_population"),
        ("malePopulation", "moi_population"),
        ("malePopulation", "destatis_population"),
    ],
    # Taiwan's under18/over65 counts, over `moi_population`.
    "children_share": [("under18Population", "dhc_population"), ("under18Population", "moi_population")],
    "elderly_share": [("over65Population", "dhc_population"), ("over65Population", "moi_population")],
    # Taiwan's `moi_adultPopulation` (18+, as INEGI's).
    "adult_share": [("adultPopulation", "inegi_population"), ("adultPopulation", "moi_population")],
    "ethnoculturalMinority_share": [("ethnoculturalMinority", "inegi_population")],
    "religious_share": [("religiousPopulation", "inegi_population")],

    # Mexico (INEGI): religion, healthcare, disability, dwellings
    "inegi_catholic_share": [("inegi_populationCatholic", "inegi_population")],
    "inegi_no_religion_share": [("inegi_populationNoReligion", "inegi_population")],
    # The other two INEGI religion breakdowns, same shape.
    "inegi_evangelical_share": [("inegi_populationEvangelicalProtestant", "inegi_population")],
    "inegi_other_religion_share": [("inegi_populationOtherReligion", "inegi_population")],
    "inegi_healthcare_coverage_rate": [("inegi_populationWithHealthcare", "inegi_population")],
    "inegi_disability_rate": [("inegi_populationDisability", "inegi_population")],
    "inegi_internet_rate": [("inegi_dwellingsInternet", "inegi_occupiedDwellings")],
    "inegi_computer_rate": [("inegi_dwellingsComputer", "inegi_occupiedDwellings")],
    "inegi_cellphone_rate": [("inegi_dwellingsCellphone", "inegi_occupiedDwellings")],
    # Occupancy is over all dwellings, unlike the amenities above (over occupied ones).
    "inegi_occupancy_rate": [("inegi_occupiedDwellings", "inegi_dwellings")],
    # car ownership (only Mexico has data)
    "car_ownership_rate": [("carHouseholds", "households")],

    # -- urban/rural, Chile (INE): partitions `ine_cl_population`; no canonical field --
    "ine_cl_urban_share": [("ine_cl_urbanPopulation", "ine_cl_population")],
    "ine_cl_rural_share": [("ine_cl_ruralPopulation", "ine_cl_population")],

    # religion, Israel (CBS): counts from each area's dominant-religion code
    "cbs_jewish_share": [("cbs_jewishPopulation", "cbs_population")],
    # pycensus renames these two to the global names
    "cbs_muslim_share": [("cbs_muslimPopulation", "cbs_population"), ("muslimPopulation", "cbs_population")],
    "cbs_christian_share": [("cbs_christianPopulation", "cbs_population"), ("christianPopulation", "cbs_population")],
    "cbs_druze_share": [("cbs_druzePopulation", "cbs_population")],
    "cbs_other_religion_share": [("cbs_otherReligionPopulation", "cbs_population")],

    # -- religious observance, Israel (CBS secular/traditional/religious/Haredi classification) --
    "cbs_secular_share": [("cbs_secularPopulation", "cbs_population")],
    "cbs_traditional_religiosity_share": [("cbs_traditionalReligiosityPopulation", "cbs_population")],
    "cbs_religious_observant_share": [("cbs_religiousObservantPopulation", "cbs_population")],
    "cbs_haredim_share": [("cbs_haredimPopulation", "cbs_population")],
    "cbs_other_religiosity_share": [("cbs_otherReligiosityPopulation", "cbs_population")],

    # WorldPop gap-fill age/sex, over WorldPop's own population (`population_worldpop` first)
    "worldpop_male_share": [("worldpop_malePopulation", "worldpop_residents"), ("worldpop_malePopulation", "population_worldpop"), ("worldpop_malePopulation", "population")],
    "worldpop_female_share": [("worldpop_femalePopulation", "worldpop_residents"), ("worldpop_femalePopulation", "population_worldpop"), ("worldpop_femalePopulation", "population")],
    "worldpop_children_share": [("worldpop_under18Population", "worldpop_residents"), ("worldpop_under18Population", "population_worldpop"), ("worldpop_under18Population", "population")],
    "worldpop_elderly_share": [("worldpop_over65Population", "worldpop_residents"), ("worldpop_over65Population", "population_worldpop"), ("worldpop_over65Population", "population")],
    "worldpop_adult_share": [("worldpop_adultPopulation", "worldpop_residents"), ("worldpop_adultPopulation", "population_worldpop"), ("worldpop_adultPopulation", "population")],
    "worldpop_urban_share": [("worldpop_urbanPopulation", "worldpop_residents"), ("worldpop_urbanPopulation", "population_worldpop"), ("worldpop_urbanPopulation", "population")],

    # WorldPop `urbanPopulation`, bare names
    "urban_share": [("urbanPopulation", "population")],
}


# Rates published by the source: (column, divisor to 0-1), first present wins; CBS is in percent, Casen already a fraction.
RATE_SOURCE_COLUMNS: dict[str, list[tuple[str, float]]] = {
    "cbs_renter_rate": [("cbs_householdsRenterRate", 100.0)],
    "cbs_owner_rate": [("cbs_householdsOwnerRate", 100.0)],
    "cbs_no_vehicle_rate": [("cbs_householdsNoVehicleRate", 100.0)],
    "cbs_foreign_resident_rate": [("cbs_foreignResidentRate", 100.0)],
    "cbs_employment_rate": [("cbs_employmentRate", 100.0)],
    "cbs_self_employed_rate": [("cbs_selfEmployedRate", 100.0)],
    "casen_poverty_rate": [("casen_cl_povertyRate", 1.0)],
    # Chile Casen multidimensional poverty, already a 0-1 share.
    "casen_poverty_rate_multidimensional": [("casen_cl_povertyRateMultidimensional", 1.0)],
    # CBS `*Rate`/`populationShare*` fields: published percentages (0-100).
    "cbs_population_share_0_19": [("cbs_populationShare019", 100.0)],
    "cbs_population_share_20_64": [("cbs_populationShare2064", 100.0)],
    "cbs_population_share_65_plus": [("cbs_populationShare65plus", 100.0)],
    "cbs_work_outside_locality_rate": [("cbs_workOutsideLocalityRate", 100.0)],
    "cbs_academic_degree_rate": [("cbs_academicDegreeRate", 100.0)],
    "cbs_households_2plus_vehicle_rate": [("cbs_households2plusVehicleRate", 100.0)],
    "cbs_institutionalized_resident_rate": [("cbs_institutionalizedResidentRate", 100.0)],
    "cbs_labor_force_participation_rate": [("cbs_laborForceParticipationRate", 100.0)],
    "cbs_top_wage_decile_employees_rate": [("cbs_topWageDecileEmployeesRate", 100.0)],
    "cbs_households_with_young_children_rate": [("cbs_householdsWithYoungChildrenRate", 100.0)],
    "cbs_households_with_young_adults_rate": [("cbs_householdsWithYoungAdultsRate", 100.0)],
    "cbs_households_with_parking_rate": [("cbs_householdsWithParkingRate", 100.0)],
}


def _add_share_columns(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Add the `SHARE_COLUMNS` ratios and rescaled `RATE_SOURCE_COLUMNS` (0-1) to `gdf`; safe after any resample."""
    for share_name, candidates in SHARE_COLUMNS.items():
        for num_col, den_col in candidates:
            if num_col in gdf.columns and den_col in gdf.columns and _share_pair_ok(_pd_total(gdf), num_col, den_col):
                gdf[share_name] = (gdf[num_col] / gdf[den_col].replace(0, np.nan)).to_numpy(dtype=float)
                gdf[share_name] = gdf[share_name].clip(0.0, 1.0)   # a part never exceeds its whole
                break
    for share_name, candidates in RATE_SOURCE_COLUMNS.items():
        for src_col, divisor in candidates:
            if src_col in gdf.columns:
                gdf[share_name] = (gdf[src_col].astype(float) / divisor).to_numpy(dtype=float)
                # drop the raw rate, or the ANOVA would see the same variable twice
                if src_col != share_name:
                    gdf = gdf.drop(columns=[src_col])
                break
    return gdf


def _share_column_sources(gdf: gpd.GeoDataFrame) -> dict[str, tuple[str, str]]:
    """`share -> (numerator, denominator)` of each `SHARE_COLUMNS` entry on `gdf`, for the Metadata tab."""
    out: dict[str, tuple[str, str]] = {}
    for share_name, candidates in SHARE_COLUMNS.items():
        if share_name not in gdf.columns:
            continue
        for num_col, den_col in candidates:
            if num_col in gdf.columns and den_col in gdf.columns and _share_pair_ok(_pd_total(gdf), num_col, den_col):
                out[share_name] = (num_col, den_col)
                break
    return out


def _write_census_metadata_json(
    city_dir: Path,
    stats_grid: gpd.GeoDataFrame,
    h3_by_resolution: dict,
    census_by_level: Optional[dict],
    country: Optional[str],
    share_source_map: dict,
) -> Path:
    """Write `results/census_metadata.json`, the rows of the map's Metadata tab.

    Args:
        city_dir: Folder of the city.
        stats_grid: Grid of the statistics resolution.
        h3_by_resolution: Grids by resolution.
        census_by_level: Census geometries by level.
        country: ISO3 code.
        share_source_map: From `_share_column_sources`.

    Returns:
        The written path.
    """
    from transitlos.map.build import _column_metadata_rows

    from .column_origins import column_origins

    columns = [str(c) for c in stats_grid.columns]
    census_population = "census_residents" in columns and bool(np.allclose(
        stats_grid["population"].to_numpy(dtype=float), stats_grid["census_residents"].to_numpy(dtype=float), equal_nan=True))
    rows = _column_metadata_rows(
        stats_grid, share_source_map=share_source_map,
        h3_by_resolution=h3_by_resolution, census_by_level=census_by_level, country=country,
        origins=column_origins(country or "", columns, census_population),
        unit_labels=json.loads(units.read_text()) if (units := Path(city_dir) / "results" / "unit_labels.json").is_file() else None,
    )
    out_path = Path(city_dir) / "results" / "census_metadata.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2))
    return out_path


def _add_share_columns_polars(df: pl.DataFrame) -> pl.DataFrame:
    """Polars mirror of `_add_share_columns` (numerator / denominator, 0 denominator -> null; plus `RATE_SOURCE_COLUMNS` rescale)."""
    exprs = []
    for share, candidates in SHARE_COLUMNS.items():
        for num, den in candidates:
            if num in df.columns and den in df.columns and _share_pair_ok(lambda c: df[c].cast(pl.Float64, strict=False).sum(), num, den):
                ratio = pl.col(num) / pl.when(pl.col(den) == 0).then(None).otherwise(pl.col(den))
                ratio = ratio.clip(0.0, 1.0)
                exprs.append(ratio.alias(share))
                break
    drop_cols = []
    for share, candidates in RATE_SOURCE_COLUMNS.items():
        for src_col, divisor in candidates:
            if src_col in df.columns:
                exprs.append((pl.col(src_col).cast(pl.Float64) / divisor).alias(share))
                if src_col != share:
                    drop_cols.append(src_col)
                break
    if exprs:
        df = df.with_columns(exprs)
    if drop_cols:
        df = df.drop(drop_cols)
    return df
