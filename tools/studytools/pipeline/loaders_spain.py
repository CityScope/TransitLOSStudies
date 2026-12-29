"""Spain and Euskadi census and survey loaders."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import geopandas as gpd
import pandas as pd

from .base import (
    _CENSUS_SKIP,
    _RATE_COLUMNS,
    _merge_elections,
    _merge_keep_both,
    _restore_population_prefix,
)


# Eustat municipal population from GISCO LAU 2021 (eustat.eus refuses scripted clients).
EUSKADI_KEEP_COLUMNS = {"eustat_population", "eustat_areaKm2", "eustat_populationDensity"}

# Finer levels fall back to "municipality" inside the loader.
EUSKADI_LEVELS: tuple[str, ...] = ("municipality", "territory")


def _euskadi_census_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """Eustat census (`states` ignored; territories derived from the AOI)."""
    from pycensus.clients.eustat import eustat

    return _restore_population_prefix(eustat.load(aoi=aoi, level=level, cache_dir=str(cache_dir)), "eustat")


# Spain INE Padron and Censo 2021; "ine_" + schema name is the keep convention for both.
SPAIN_KEEP_COLUMNS = {
    "ine_population",
    "ine_malePopulation",
    "ine_femalePopulation",
    "ine_households",
    "ine_educationPrimaryOrLessPopulation",
    "ine_educationSecondaryPopulation",
    "ine_educationUniversityPopulation",
    "ine_laborForce",
    "ine_foreignBornPopulation",
}

# `section` is the finest level with data; finest first.
SPAIN_LEVELS: tuple[str, ...] = ("section", "municipality", "province")


def _spain_census_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """INE Padron joined with Censo 2021 and ADRH income on GEOID (`states` ignored).

    A failing extra source is skipped.
    """
    from pycensus.clients.ine import censo2021, ine

    data_dir = str(Path(cache_dir) / "spain")
    result = _restore_population_prefix(
        ine.load(aoi=aoi, level=level, cache_dir=str(cache_dir), data_dir=data_dir), "ine"
    )
    try:
        if "censo2021" in _CENSUS_SKIP:
            raise RuntimeError("left out (not chosen)")
        extra = censo2021.load(aoi=aoi, level=level, cache_dir=str(cache_dir), data_dir=data_dir)
        extra_cols = [c for c in extra.columns if c not in ("geometry",)]
        result = _merge_keep_both(result, extra[extra_cols], "censo2021_")
    except Exception as exc:  # pragma: no cover - network/data availability varies
        print(f"[pipeline] skipping Spain censo2021 join, keeping Padron population only: {exc}")
    # INE ADRH income atlas, per section and municipality.
    if level in ("section", "municipality") and len(result) and "adrh" not in _CENSUS_SKIP:
        try:
            from pycensus.economy.income.regions.spain import adrh

            provinces = sorted({str(g)[:2] for g in result["GEOID"]})
            attrs = adrh.load_attributes(provinces, level, data_dir=data_dir)
            if level == "section":   # Basque sections: Eustat table; ADRH wins on shared columns
                from pycensus.economy.income.regions.spain.adrh.eustat_sections import load_sections

                eus = load_sections(provinces, data_dir=data_dir)
                if len(eus):
                    attrs = attrs.set_index("GEOID").combine_first(eus.set_index("GEOID")).reset_index()
            result = _merge_keep_both(result, attrs, "adrh_")
        except Exception as exc:  # pragma: no cover - network/data availability varies
            print(f"[pipeline] skipping Spain ADRH income join: {exc}")
    return _spain_housing_extras(result, level, data_dir)


def _spain_elections(
    result: gpd.GeoDataFrame, level: str, data_dir: str, provinces: list, basque: list, elect: bool,
) -> gpd.GeoDataFrame:
    """Add the national, municipal and Basque election results per section."""
    if level == "section" and elect:   # Congreso 2023, municipal 2023, Parlamento Vasco 2024
        try:
            from pycensus.society.elections.regions.spain import infoelectoral as el

            for fn, kw in ((el.load_congreso_2023, {}), (el.load_municipal_2023, {}),
                           (el.load_parlamento_vasco_2024, {"provinces": basque})):
                if "provinces" in kw and not kw["provinces"]:
                    continue
                try:
                    t = fn(level="section", provinces=kw.get("provinces", provinces), data_dir=data_dir)
                    result = _merge_elections(result, t, SPAIN_KEEP_COLUMNS, "ine_")
                except Exception as exc:  # pragma: no cover
                    print(f"[pipeline] skipping Spain election {fn.__name__}: {exc}")
        except Exception as exc:  # pragma: no cover
            print(f"[pipeline] skipping Spain elections: {exc}")
    return result


_SPAIN_COUNT_EXTRAS = {"ine_serpavi_n_vc_2024", "ine_dwellings", "ine_eustat_dwellingsTotal", "ine_eustat_dwellingsFamily",
                       "ine_eustat_dwellingsMain", "ine_eustat_dwellingsOther", "ine_emal_deposits"}


def _spain_housing_extras(result: gpd.GeoDataFrame, level: str, data_dir: str) -> gpd.GeoDataFrame:
    """Add rents, prices, dwellings, tourism, migration, Basque income and elections to the section or municipality table.

    Sources: SERPAVI, INE, MIVAU, Census 2021, Eustat, EMAL; each is optional (a failure prints and keeps the rest).
    """
    import pandas as pd

    from pycensus.land.housing.regions.spain import serpavi, valor_tasado
    from pycensus.clients.ine.ine_tables import load_migration_balance, load_tourist_dwellings

    if not len(result) or level not in ("section", "municipality"):
        return result
    rent, value, tables, basque_on = ("housing_rent" not in _CENSUS_SKIP, "housing_value" not in _CENSUS_SKIP, "ine_tables" not in _CENSUS_SKIP,
                                      "eustat_housing" not in _CENSUS_SKIP)   # sources the run leaves out
    censo, elect = "censo2021" not in _CENSUS_SKIP, "elections" not in _CENSUS_SKIP
    provinces = sorted({str(g)[:2] for g in result["GEOID"]})
    mun_key = result["GEOID"].astype(str).str[:5]
    new_cols: list = []

    def attach(frame: pd.DataFrame, mapping: dict, on_mun: bool = False) -> None:
        """Merge the mapped columns of `frame` by GEOID (or by municipality code)."""
        nonlocal result
        keep = frame[["GEOID", *[c for c in mapping if c in frame.columns]]].rename(columns=mapping)
        if on_mun:
            keep = keep.rename(columns={"GEOID": "_mun"})
            result = result.assign(_mun=mun_key.to_numpy()).merge(keep, on="_mun", how="left").drop(columns="_mun")
        else:
            result = result.merge(keep, on="GEOID", how="left")
        new_cols.extend(c for c in mapping.values() if c in result.columns)

    try:  # SERPAVI rent
        if not rent:
            raise RuntimeError("left out (not chosen)")
        sp = serpavi.load_attributes(provinces, level, data_dir)
        mapping = {}
        for y in (2024, 2016, 2011):
            mapping[f"serpavi_rent_m2_median_vc_{y}"] = f"ine_serpavi_rent_m2_median_vc_{y}"
        for y in (2024, 2016):
            mapping[f"serpavi_rent_total_median_vc_{y}"] = f"ine_serpavi_rent_total_median_vc_{y}"
        for name in ("rent_m2_median_vu_2024", "rent_m2_p25_vc_2024", "rent_m2_p75_vc_2024", "area_m2_median_vc_2024", "n_vc_2024", "rent_m2_latest"):
            mapping[f"serpavi_{name}"] = f"ine_serpavi_{name}"
        attach(sp, mapping)
    except Exception as exc:  # pragma: no cover
        print(f"[pipeline] skipping SERPAVI rent join: {exc}")
    try:  # tourist dwellings and net migration (INE tables, municipality)
        if not tables:
            raise RuntimeError("left out (not chosen)")
        tour = load_tourist_dwellings(provinces, data_dir)
        attach(tour, {f"ine_tourist_{k}_{t}": f"ine_tourist_{k}_{t}" for k in ("dwellings", "places", "dwellings_share") for t in ("2020M08", "2026M05")}, on_mun=True)
        mig = load_migration_balance(provinces, data_dir)
        attach(mig, {f"ine_netmig_{k}_2024": f"ine_netmig_{k}_2024" for k in ("total", "exterior", "interior")}, on_mun=True)
    except Exception as exc:  # pragma: no cover
        print(f"[pipeline] skipping Spain tourism / migration joins: {exc}")
    try:  # appraised value (municipality natives, over 25,000 people)
        if not value:
            raise RuntimeError("left out (not chosen)")
        vt = valor_tasado.load_attributes(data_dir)
        attach(vt, {f"valor_tasado_{k}_T2A{y}": f"ine_valor_tasado_{k}_eur_m2_{y}" for k in ("total", "new", "old") for y in (2026, 2016)}, on_mun=True)
    except Exception as exc:  # pragma: no cover
        print(f"[pipeline] skipping Spain appraised value join: {exc}")
    if level == "section" and censo:
        try:  # Census 2021 dwelling use + district-level tenure / year built / floor area / building type
            from pycensus.clients.ine.censo2021.housing import load_section_housing

            ch = load_section_housing(data_dir).drop(columns=["district", "household_size_mean"], errors="ignore")
            attach(ch, {c: f"ine_{c}" for c in ch.columns if c != "GEOID"})
        except Exception as exc:  # pragma: no cover
            print(f"[pipeline] skipping Census 2021 dwelling tenure join: {exc}")
    basque = [p for p in provinces if p in ("01", "20", "48")]
    if basque and basque_on:
        try:
            from pycensus.clients.eustat.eustat import housing_income as hi

            em = hi.load_emal_municipal(2025, data_dir, tuple(basque))
            em16 = hi.load_emal_municipal(2016, data_dir, tuple(basque)).rename(columns={"emalRentM2": "emalRentM2_2016"})
            em = em.merge(em16[["GEOID", "emalRentM2_2016"]], on="GEOID", how="left")
            attach(em, {"emalRentM2": "ine_emal_rent_m2_2025", "emalRentM2_2016": "ine_emal_rent_m2_2016", "emalRentMonthly": "ine_emal_rent_monthly_2025",
                        "emalDeposits": "ine_emal_deposits"}, on_mun=True)
            if level == "section":
                inc = hi.load_income_sections(tuple(basque), data_dir)
                attach(inc, {c: f"ine_eustat_{c}" for c in inc.columns if c.startswith("income")})
                if "20" in basque:
                    dw = hi.load_dwellings_sections(data_dir)
                    attach(dw, {c: f"ine_eustat_{c[:-3]}Share" if c.endswith("Pct") else f"ine_eustat_{c}" for c in dw.columns if c.startswith("dwelling")})
        except Exception as exc:  # pragma: no cover
            print(f"[pipeline] skipping Basque housing / income join: {exc}")
    result = _spain_elections(result, level, data_dir, provinces, basque, elect)
    for c in new_cols:   # sources publishing 0-100 percentages -> 0-1 shares
        if c in result.columns and (c.startswith("ine_tourist_dwellings_share_") or (c.startswith("ine_eustat_dwellings") and c.endswith("Share"))):
            result[c] = pd.to_numeric(result[c], errors="coerce") / 100.0
    SPAIN_KEEP_COLUMNS.update(new_cols)
    _RATE_COLUMNS.update(c for c in new_cols if c not in _SPAIN_COUNT_EXTRAS)
    return result


# Eustat municipal indicators INE lacks, joined by 5-digit GEOID (prefix "eustat_").
EUSTAT_MUNICIPAL_KEEP_COLUMNS = {
    "eustat_establishments",
    "eustat_birthsPeriod2021_2025",
    "eustat_deathsPeriod2021_2025",
}

EUSTAT_MUNICIPAL_LEVELS: tuple[str, ...] = ("municipality",)


def _eustat_municipal_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """Eustat BDE municipality indicators on GISCO LAU polygons (`states` ignored); empty for other levels."""
    import geopandas as gpd
    import pandas as pd

    from pycensus.clients.eustat import geography as euskadi_geography
    from pycensus.clients.eustat.eustat import municipal_indicators

    if level != "municipality":
        return gpd.GeoDataFrame({"GEOID": []}, geometry=gpd.GeoSeries([], crs=4326), crs=4326)

    territory_codes = euskadi_geography.territories_in_aoi(aoi, cache_dir=cache_dir)
    if not territory_codes:
        return gpd.GeoDataFrame({"GEOID": []}, geometry=gpd.GeoSeries([], crs=4326), crs=4326)

    boundaries = euskadi_geography.load_boundaries_multi(
        "municipality", regions=territory_codes, aoi=aoi, cache_dir=cache_dir
    )
    indicator_frames = [municipal_indicators.load_municipal_indicators(terr) for terr in territory_codes]
    indicators = pd.concat(indicator_frames, ignore_index=True) if indicator_frames else pd.DataFrame({"GEOID": []})
    # Extra Eustat tables: bare names for global-schema features, `eustat_` for the rest.
    from pycensus.canonical import global_feature_names

    glob = global_feature_names()
    extra_frames = [municipal_indicators.load_extra_indicators(terr) for terr in territory_codes]
    extra = pd.concat(extra_frames, ignore_index=True) if extra_frames else pd.DataFrame({"GEOID": []})
    extra = extra.rename(columns={c: (c if c in glob or c == "GEOID" else f"eustat_{c}") for c in extra.columns})
    indicators = indicators.merge(extra, on="GEOID", how="outer") if len(indicators) else extra

    merged = boundaries.merge(indicators, on="GEOID", how="left")
    return gpd.GeoDataFrame(merged, geometry="geometry", crs=boundaries.crs)
DONOSTIA_PMUS_KEEP_COLUMNS: set = set()
EM_CAPV_KEEP_COLUMNS: set = set()


def _em_capv_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """Basque mobility study 2021: trips by mode per comarca of origin, capitals apart (`emcapv_`)."""
    from pycensus.transport.mobility.regions.spain.euskadi import em_capv

    return em_capv.load(aoi=aoi, cache_dir=str(cache_dir))


def _donostia_pmus_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """Donostia trips by mode per neighbourhood (`donpmus_`)."""
    from pycensus.transport.mobility.regions.spain.euskadi import donostia_pmus

    return donostia_pmus.load(aoi=aoi, cache_dir=str(cache_dir))
