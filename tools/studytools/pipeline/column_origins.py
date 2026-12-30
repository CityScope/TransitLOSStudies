"""True source and native resolution of the columns the pipeline's loaders join (from the pyCensus schemas)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

Origin = Tuple[str, str]

#: ISO3 -> pyCensus election folders the loaders call (under `society/elections/regions`).
ELECTION_SOURCES: Dict[str, Tuple[str, ...]] = {
    "USA": ("usa/precincts",), "MEX": ("mexico/guadalajara/ine_computos",), "ISR": ("israel/knesset",), "CAN": ("canada/toronto/city_of_toronto",),
    "ESP": ("spain/infoelectoral",), "AND": ("andorra/eleccions_ad",), "DEU": ("germany/hamburg/wahlen_hamburg",), "TWN": ("taiwan/cec",),
    "CHL": ("chile/gran_concepcion/servel",),
}
#: Units the loaders deliver where the schema's finest unit has no polygons.
UNIT_NAMES = {"mesa": "census section", "local": "polling place", "ballot_box": "polling station", "poll": "polling division",
              "seccion": "electoral section", "gemeinde": "municipality"}
#: Column prefix -> pyCensus folder of the survey loader.
SURVEY_SOURCES = {
    "midhh_": "transport/mobility/regions/germany/hamburg/mid", "tpemode_": "transport/mobility/regions/taiwan/taipei/mode_use",
    "imepeod_": "transport/mobility/regions/mexico/guadalajara/imeplan_eod", "donpmus_": "transport/mobility/regions/spain/euskadi/donostia_pmus",
    "emcapv_": "transport/mobility/regions/spain/euskadi/em_capv",
}
#: Columns or prefixes (ending in `_`) of sources without a pyCensus schema level: (source, native level).
LOADER_COLUMNS: Dict[str, Origin] = {
    "casen_": ("Casen small-area poverty estimates (Chile)", "comuna"), "sii_cl_": ("SII (Chile), workers by employer", "comuna"),
    "socialStatusIndex": ("Hamburg Sozialmonitoring", "statistical area"), "socialDynamicsIndex": ("Hamburg Sozialmonitoring", "statistical area"),
}
#: Bare commuter columns that come with the Israeli commute table.
CBS_COMMUTE = ("publicTransportCommuters", "carCommuters", "walkCommuters", "bikeCommuters", "motorcycleCommuters", "motorizedCommuters")

#: Shares of the survey areas, under the names of the tables and of the maps.
SURVEY_SHARES = ("transit_over_motorized_share", "walk_commute_share", "active_commute_share", "transit_share", "walk_share", "active_share")


def _schema(folder: str) -> dict:
    """`schema.json` of a pyCensus folder ({} without pyCensus)."""
    try:
        import pycensus

        return json.loads((Path(pycensus.__file__).parent / folder / "schema.json").read_text(encoding="utf-8"))
    except (ImportError, OSError, ValueError):
        return {}


def _unit(feature: dict) -> str:
    levels = feature.get("native_levels") or []
    return UNIT_NAMES.get(levels[0], levels[0].replace("_", " ")) if levels else ""


def _elections(country: str, columns: Sequence[str]) -> Dict[str, Origin]:
    """Origin of the `elec_<scope>_<year>...` columns: the unit of that election in the country's loader."""
    by_election: Dict[str, Origin] = {}
    for folder in ELECTION_SOURCES.get(country, ()):
        schema = _schema(f"society/elections/regions/{folder}")
        for feature in schema.get("features", []):
            m = re.match(r"elec_[a-z]+_\d{4}[a-z]*_", feature["feature_name"])
            if m and _unit(feature):
                by_election.setdefault(m.group(0), (schema.get("full_name", "").split(";")[0], _unit(feature)))
    out = {}
    for col in columns:
        m = re.match(r"elec_[a-z]+_\d{4}[a-z]*_", col)
        if m and m.group(0) in by_election:
            out[col] = by_election[m.group(0)]
    return out


def _surveys() -> Dict[str, Origin]:
    out = {}
    for prefix, folder in SURVEY_SOURCES.items():
        schema = _schema(folder)
        unit = next((_unit(f) for f in schema.get("features", []) if _unit(f)), "")
        if unit:
            out[f"{prefix}*"] = (schema.get("full_name", "").split(";")[0].split(" -- ")[0], unit)
    return out


def _us_housing(columns: Sequence[str]) -> Dict[str, Origin]:
    schema = _schema("land/housing/regions/usa/housing")
    name = schema.get("full_name", "US housing sources")
    units = {f["feature_name"]: _unit(f) for f in schema.get("features", [])}
    out = {}
    for col in columns:
        unit = units.get(col[len("ushs_"):]) if col.startswith("ushs_") else None
        if unit:
            out[col] = (name, "ZIP code (5-digit)" if unit == "zip5" else unit)
    return out


def _zensus_grid(columns: Sequence[str]) -> Dict[str, Origin]:
    """Germany: the columns of the Zensus 100 m tables, which also give `population`."""
    try:
        from pycensus.clients.destatis.zensus_grid.loader import EXTRA_TABLES
    except ImportError:
        return {}
    names = {n for _, _, mapping in EXTRA_TABLES.values() for n in mapping.values()}
    if not any(f"destatis_{n}" in columns for n in names):
        return {}
    origin = ("Destatis Zensus 2022", "100 m grid")
    out = {c: origin for c in columns if c.removeprefix("destatis_") in names}
    out.update({c: origin for c in ("population", "census_residents") if c in columns})
    return out


def column_origins(country: str, columns: Sequence[str], census_population: bool = True) -> Dict[str, Origin]:
    """Origins only the study knows: its election, survey and housing loaders.

    Args:
        country: ISO3 code.
        columns: Columns of the statistics grid.
        census_population: `population` is the census figure, not WorldPop.

    Returns:
        `{column or prefix*: (source, native level)}`.
    """
    from transitlos.map.build.sources import _METADATA_SOURCE_INFO

    from .column_names import CENSUS_WORLDPOP_GAPFILL_POPULATION_COLUMN

    out: Dict[str, Origin] = {f"{p}*" if p.endswith("_") else p: o for p, o in LOADER_COLUMNS.items()}
    out.update(_surveys())
    if "cbscommute_commuteTotal" in columns:
        out.update({c: _METADATA_SOURCE_INFO["cbscommute_"] for c in CBS_COMMUTE if c in columns})
    column = CENSUS_WORLDPOP_GAPFILL_POPULATION_COLUMN.get(country, "")
    info = _METADATA_SOURCE_INFO.get(column.removesuffix("population"))
    if info and "census_residents" in columns:
        out["census_residents"] = info
        if census_population:
            out["population"] = info
    if "worldpop_residents" in columns:
        out["worldpop_residents"] = _METADATA_SOURCE_INFO["worldpop_"]
    out.update(_elections(country, columns))
    out.update(_us_housing(columns))
    if country == "AND":
        out.update({c: ("ENM 2050 citizen survey (CRES 2021)", "parish") for c in SURVEY_SHARES if c in columns})
    if country == "DEU":
        out.update(_zensus_grid(columns))
    return out
