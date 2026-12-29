"""Which survey units the national fit uses, with which share and weight (``transitlos.country.survey_units``; after ``national_data.py``, before ``national_fit.py``).

    python3 fit/unit_rules.py

``additional_data/fit/survey_pairs.csv``: the cities with a survey of every purpose and the commuting share (``survey_pairs.py``); ``additional_data/fit/units_all_trips.csv``: the units of a commuting survey that take the all-trips share of their city.
"""
from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import polars as pl
from transitlos.country import survey_units

HERE = Path(__file__).resolve().parents[1]
DATA, INPUTS = HERE / "data" / "national_fit", HERE / "additional_data" / "fit"
EXTRACTS = ("spain", "canary_islands", "ceuta", "melilla")     # OpenStreetMap extracts of the shared cache
COMMUTE = ("ine_urban", "ecepov")


def signs() -> Callable:
    """The signs that services are missing (``transitlos.country.services.signs``) for Spain."""
    sys.path.insert(0, str(HERE / "code"))
    from country_spec import CACHE, SPAIN
    from transitlos.country import services

    return services.signs(SPAIN, [CACHE / "osm" / f"{x}.osm.pbf" for x in EXTRACTS])


def commute_ratio() -> tuple:
    """``survey_units.commute_ratio`` of the Spanish cities."""
    return survey_units.commute_ratio(pl.read_csv(INPUTS / "survey_pairs.csv"))


def cells() -> pl.DataFrame:
    """``survey_units.cells`` of the Spanish fit."""
    return survey_units.cells(DATA)


def barcelona_ratios() -> dict:
    """``{(place, GEOID): ratio}`` of the units of a commuting survey around Barcelona: that of their comarca in the area's survey of all trips."""
    import geopandas as gpd
    from country_spec import SPAIN
    from pycensus.clients.ine.geography import municipalities_named
    from pycensus.transport.mobility.regions.spain.barcelona import emef

    u = gpd.read_parquet(SPAIN.unit("08") / "results" / "outcomes.parquet").to_crs(4326)
    u = u[u["basis"].isin(COMMUTE)]
    m = municipalities_named(None).to_crs(4326)[["GEOID", "geometry"]].rename(columns={"GEOID": "municipality"})
    j = gpd.sjoin(gpd.GeoDataFrame(u[["GEOID"]], geometry=u.representative_point(), crs=4326), m, predicate="within")
    ratio, comarca = emef.all_trips_ratio(), emef.comarca_of_municipality()
    return {("08", g): ratio[comarca[str(c)]] for g, c in zip(j["GEOID"], j["municipality"]) if str(c) in comarca}


def main(folder: Path = DATA) -> None:
    """Writes the units used by the fit into ``folder``."""
    survey_units.write(folder, signs(), pl.read_csv(INPUTS / "survey_pairs.csv"), pl.read_csv(INPUTS / "units_all_trips.csv", schema_overrides={"place": pl.String}), COMMUTE, ("em_capv",), barcelona_ratios())


if __name__ == "__main__":
    main()
