"""Census loaders of Mexico, Israel and Taiwan."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import geopandas as gpd

from .base import (
    _CENSUS_SKIP,
    _RATE_COLUMNS,
    _is_rate_col,
    _merge_elections,
    _restore_population_prefix,
    _schema_columns,
)


# Every field of pycensus `inegi/schema.json`; INEGI has no race or workplace-jobs source.
# Names are the global schema ones where an exact equivalent exists.
INEGI_KEEP_COLUMNS = {
    "inegi_population",
    "inegi_malePopulation",
    "inegi_femalePopulation",
    "inegi_population15plus",
    "inegi_adultPopulation",
    "inegi_ethnoculturalMinority",
    "inegi_populationCatholic",
    "inegi_populationEvangelicalProtestant",
    "inegi_populationOtherReligion",
    "inegi_populationNoReligion",
    "inegi_religiousPopulation",
    "inegi_laborForce",
    "inegi_employedResidents",
    "inegi_unemployedResidents",
    "inegi_populationWithHealthcare",
    "inegi_populationWithoutHealthcare",
    "inegi_populationDisability",
    "inegi_educationMeanGrade",
    "inegi_households",
    "inegi_dwellings",
    "inegi_occupiedDwellings",
    "inegi_dwellingsInternet",
    "inegi_dwellingsComputer",
    "inegi_dwellingsCellphone",
    "inegi_carHouseholds",
}

# Finest first: each coarser level only backfills the H3 cells still missing a value.
INEGI_LEVELS: tuple[str, ...] = ("block", "ageb", "municipality", "state")


def _mexico_census_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """INEGI census with the 2024 presidential result on AGEBs and municipalities."""
    from pycensus.clients.inegi import inegi

    gdf = inegi.load(
        aoi=aoi, states=states, level=level, cache_dir=str(cache_dir), data_dir=str(Path(cache_dir) / "mexico")
    )
    gdf = _restore_population_prefix(gdf, "inegi")
    if level in ("ageb", "municipality") and len(gdf) and "mx_elections" not in _CENSUS_SKIP and "elections" not in _CENSUS_SKIP:   # 2024 presidential (casilla -> seccion -> H3)
        # municipality: fallback for cells outside the urban AGEBs
        try:
            from pycensus.society.elections.regions.mexico.guadalajara import ine_computos as el

            t = el.load("national", level=level, census_geometry={level: gdf[["GEOID", "geometry"]]}, aoi=aoi)
            gdf = _merge_elections(gdf, t, INEGI_KEEP_COLUMNS, "inegi_")
        except Exception as exc:  # pragma: no cover - network/data availability varies
            print(f"[pipeline] skipping Mexico election join: {exc}")
    return gdf


# Israel CBS (prefix "cbs_"), finest first.
ISRAEL_KEEP_COLUMNS = {
    "cbs_population",
    "cbs_households",
    "cbs_populationDensity",
    "cbs_populationChangeSince2008",
    "cbs_sexRatio",
    "cbs_ageMedian",
    "cbs_populationShare019",
    "cbs_populationShare2064",
    "cbs_populationShare65plus",
    "cbs_dependencyRatio",
    "cbs_householdSizeMean",
    "cbs_employmentRate",
    "cbs_selfEmployedRate",
    "cbs_employeesMedianAnnualWage",
    "cbs_workOutsideLocalityRate",
    "cbs_academicDegreeRate",
    "cbs_householdsOwnerRate",
    "cbs_householdsRenterRate",
    "cbs_householdsNoVehicleRate",
    "cbs_households2plusVehicleRate",
    "cbs_foreignResidentRate",
    # derived from Foreign_pcnt x population (CBS has no foreign-born count)
    "cbs_foreignBornPopulation",
    "cbs_institutionalizedResidentRate",
    "cbs_ageMedianMale",
    "cbs_ageMedianFemale",
    "cbs_laborForceParticipationRate",
    "cbs_workHoursMeanWeekly",
    "cbs_selfEmployedMedianAnnualWage",
    "cbs_topWageDecileEmployeesRate",
    "cbs_householdsWithYoungChildrenRate",
    "cbs_householdsWithYoungAdultsRate",
    "cbs_childrenBornMean",
    "cbs_householdsWithParkingRate",
    # from each area's dominant-religion class (cbs/loader.py)
    "cbs_jewishPopulation",
    "cbs_muslimPopulation",
    "cbs_christianPopulation",
    "cbs_druzePopulation",
    "cbs_otherReligionPopulation",
    # from each area's degree-of-religiosity class
    "cbs_secularPopulation",
    "cbs_traditionalReligiosityPopulation",
    "cbs_religiousObservantPopulation",
    "cbs_haredimPopulation",
    "cbs_otherReligiosityPopulation",
}
ISRAEL_KEEP_COLUMNS = set(ISRAEL_KEEP_COLUMNS) | _schema_columns("israel", "cbs", "cbs_")

ISRAEL_LEVELS: tuple[str, ...] = ("statistical_area", "locality")


ISRAEL_COMMUTE_KEEP_COLUMNS: set = set()   # filled from the schema below (every feature of pycensus israel/cbs_commute)


def _israel_commute_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """Census 2022 means of transport to work, level `commute_area`."""
    from pycensus.transport.mobility.regions.israel import cbs_commute

    return cbs_commute.load(aoi=aoi, level=level, cache_dir=str(cache_dir))


# Travel surveys: Guadalajara EOD 2023, Taipei DOT 2018.
IMEPLAN_EOD_KEEP_COLUMNS: set = set()
TAIPEI_MODE_USE_KEEP_COLUMNS: set = set()


def _empty_units() -> gpd.GeoDataFrame:
    """Empty GEOID layer."""
    return gpd.GeoDataFrame({"GEOID": []}, geometry=[], crs=4326)


def _imeplan_eod_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """Guadalajara EOD 2023 commuters by mode per AGEB, then microzone and centralidad; empty outside the survey."""
    from pycensus.transport.mobility.regions.mexico.guadalajara import imeplan_eod

    return imeplan_eod.load(aoi=aoi, level=level, cache_dir=str(cache_dir), data_dir=str(Path(cache_dir) / "mexico"))


def _taipei_mode_use_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """Mode shares (`tpemode_`): `district` = Taipei City (DOT survey 2018); `traffic_zone` = New Taipei (MOTC survey 2010),
    for cells outside Taipei City.
    """
    from pycensus.transport.mobility.regions.taiwan.greater_taipei import shuangbei_commute
    from pycensus.transport.mobility.regions.taiwan.taipei import mode_use as taipei_mode_use

    if level == "traffic_zone":
        g = shuangbei_commute.load(cache_dir=str(cache_dir), data_dir=str(Path(cache_dir) / "taiwan"))
        g = g[g["county"] == "New Taipei City"].rename(columns={"sample_trips": "sample_commute_trips"})
    else:
        g = taipei_mode_use.load(cache_dir=str(cache_dir), data_dir=str(Path(cache_dir) / "taiwan"))
    g = g[g.intersects(aoi.to_crs(4326).union_all())] if aoi is not None else g
    keep = [c for c in g.columns if c not in ("GEOID", "geometry", "name", "year", "sample_residents", "zone", "districts", "county")]
    return g[["GEOID", "geometry", *keep]].rename(columns={c: "tpemode_" + c for c in keep}).reset_index(drop=True)


def _israel_census_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """CBS census with Knesset 25 (2022) results; statistical areas are completed with locality remainders (`states` ignored)."""
    from pycensus.clients.cbs import cbs

    gdf = _restore_population_prefix(cbs.load(aoi=aoi, level=level, cache_dir=str(cache_dir)), "cbs")
    if level == "statistical_area":   # Knesset 25 (ballot boxes -> H3 -> areas)
        try:
            from pycensus.society.elections.regions.israel.knesset import load_knesset

            localities = sorted({int(str(g)[:4]) for g in gdf["GEOID"]})[:50]
            import pandas as pd

            parts = []
            for loc in localities:   # per locality: one without data must not sink the rest
                try:
                    parts.append(load_knesset(25, localities=(loc,), data_dir=str(Path(cache_dir) / "israel_elections")).census)
                except Exception as exc:  # pragma: no cover
                    print(f"[pipeline] Israel election: locality {loc} skipped: {str(exc)[:80]}")
            t = pd.concat(parts)
            gdf = _merge_elections(gdf, t, ISRAEL_KEEP_COLUMNS, "cbs_")
        except Exception as exc:  # pragma: no cover - network/data availability varies
            print(f"[pipeline] skipping Israel election join: {exc}")
        # Statistical areas cover only larger localities: add each locality minus its areas as a remainder.
        try:
            from pycensus.remainder import add_remainders

            loc = _restore_population_prefix(cbs.load(aoi=aoi, level="locality", cache_dir=str(cache_dir)), "cbs")
            counts = [c for c in gdf.columns if c not in ("GEOID", "geometry") and not _is_rate_col(c if c.startswith("cbs_") else f"cbs_{c}")
                      and pd.api.types.is_numeric_dtype(gdf[c])]
            n0 = len(gdf)
            gdf = add_remainders(gdf, loc, counts)
            print(f"[pipeline] Israel statistical areas: {n0} + {len(gdf) - n0} locality remainders")
        except Exception as exc:  # pragma: no cover
            print(f"[pipeline] Israel locality remainders not added: {type(exc).__name__}: {str(exc)[:120]}")
    if level == "locality" and len(gdf):   # Knesset 25 summed per locality: the localities without statistical areas
        try:
            from pycensus.society.elections.regions.israel.knesset import load_knesset_localities

            t = load_knesset_localities(25, localities=sorted({int(str(g)) for g in gdf["GEOID"] if str(g).isdigit()}),
                                        data_dir=str(Path(cache_dir) / "israel_elections"))
            gdf = _merge_elections(gdf, t, ISRAEL_KEEP_COLUMNS, "cbs_")
        except Exception as exc:  # pragma: no cover - network/data availability varies
            print(f"[pipeline] skipping Israel locality election join: {exc}")
    return gdf


# Taiwan MOI RIS: households ODRP014, indigenous ODRP013.
TAIWAN_KEEP_COLUMNS = {
    "moi_population", "moi_malePopulation", "moi_femalePopulation",
    "moi_households", "moi_ethnoculturalMinority",
    # ODRP014 single years (top-coded 100+); medianAge is a rate column.
    "moi_under18Population", "moi_adultPopulation", "moi_over65Population", "moi_medianAge",
}

# Village boundaries are OSM admin_level=9 checked against MOI codes; `nation` has no source.
TAIWAN_LEVELS: tuple[str, ...] = ("village", "district", "county_city")


def _taiwan_census_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """MOI RIS census with real-price data and 2022 and 2024 election results."""
    from pycensus.clients.moi import moi

    gdf = moi.load(aoi=aoi, level=level, cache_dir=str(cache_dir), data_dir=str(Path(cache_dir) / "taiwan"))
    gdf = _restore_population_prefix(gdf, "moi")
    gdf = _taiwan_realprice_extras(gdf, level, cache_dir)
    if level in ("village", "district", "county_city"):   # 2024 presidential + legislative, 2022 mayor + council (village-native)
        from pycensus.society.elections.regions.taiwan import cec as el

        for fn, kw in ((el.load_presidential, 2024), (el.load_legislative, 2024), (el.load_mayor, 2022), (el.load_council, 2022)):
            try:
                # every county of the area
                t = fn(kw, counties=tuple(sorted({str(g)[:5] for g in gdf["GEOID"]})), level=level,
                       data_dir=str(Path(cache_dir) / "taiwan_elections"), with_h3=False).census
                gdf = _merge_elections(gdf, t, TAIWAN_KEEP_COLUMNS, "moi_")
            except Exception as exc:  # pragma: no cover - network/data availability varies
                print(f"[pipeline] skipping Taiwan election {fn.__name__}: {exc}")
    return gdf


def _taiwan_realprice_extras(gdf: gpd.GeoDataFrame, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """Join the MOI real-price registry (sale, pre-sale, rent per m2; native = district) by GEOID prefix."""

    from pycensus.land.housing.regions.taiwan.moi_realprice import load_realprice

    width = {"village": 8, "district": 8, "county_city": 5}.get(level)
    if width is None or not len(gdf):
        return gdf
    # Registry county letters from the loaded county codes; default Taipei and New Taipei.
    from pycensus.clients.moi.constants import COUNTY_CODES as _CC
    from pycensus.land.housing.regions.taiwan.moi_realprice import CITY_LETTERS

    names = {_CC.get(str(g)[:5]) for g in gdf["GEOID"]}  # every county of the area
    letters = tuple(sorted(k for k, v in CITY_LETTERS.items() if v in names)) or ("a", "f")
    out = gdf
    new_cols: list = []
    for year in (2025, 2016, 2013):
        try:
            rp = load_realprice(year, "county_city" if level == "county_city" else "district", letters, str(Path(cache_dir) / "taiwan"))
        except Exception as exc:  # pragma: no cover - network/data availability varies
            print(f"[pipeline] skipping Taiwan real-price {year}: {exc}")
            continue
        keep = ["realPriceSaleM2", "realPricePresaleM2", "realRentM2"] + (["realPriceSaleCount", "realPricePresaleCount", "realRentCount"] if year == 2025 else [])
        rp = rp[["GEOID", *[c for c in keep if c in rp.columns]]]
        rp = rp.rename(columns={c: f"moi_{c}_{year}" if c.endswith("M2") else f"moi_{c}" for c in rp.columns if c != "GEOID"})
        rp["_key"] = rp.pop("GEOID").astype(str).str[:width]
        out = out.assign(_key=out["GEOID"].astype(str).str[:width]).merge(rp, on="_key", how="left").drop(columns="_key")
        new_cols += [c for c in rp.columns if c != "_key"]
    TAIWAN_KEEP_COLUMNS.update(new_cols)
    _RATE_COLUMNS.update(c for c in new_cols if c.endswith(("M2_2025", "M2_2016", "M2_2013")))
    return out
