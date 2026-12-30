"""Names of the population, workplaces and canonical census columns."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional
import pandas as pd

from .base import (
    _census_population_column,
    CENSUS_COLUMN_PREFIXES,
    WORKPLACES_COLUMN_CANDIDATES,
    US_LAST_ELECTION_COLUMNS,
    _CENSUS_RATE_SUBSTRINGS,
    _RATE_COLUMNS,
)
from .shares import (
    RATE_SOURCE_COLUMNS,
    SHARE_COLUMNS,
)


# A workplaces column, when present, adds `pop_workplaces_total` (absolute) and `pop_workplaces_density` (per km2).
# The map tells absolute from relative fields by these names.

POP_WORKPLACES_TOTAL_COLUMN = "pop_workplaces_total"
GLOBAL_WORKPLACES_COLUMN = "workplaces"  # global schema name
GLOBAL_POP_AND_WORKPLACES_COLUMN = "populationAndWorkplaces"  # global schema name
POP_WORKPLACES_DENSITY_COLUMN = "pop_workplaces_density"
WORLDPOP_RESIDENTS_COLUMN = "worldpop_residents"

# Cities whose map `population` is WorldPop, not census.
WORLDPOP_ONLY_POPULATION_CITIES = frozenset({"beerseba", "shanghai", "andorra"})


def workplaces_column(gdf: pd.DataFrame) -> Optional[str]:
    """The workplaces count column (`WORKPLACES_COLUMN_CANDIDATES` or a `_workplaces_total` name), or None."""
    for col in WORKPLACES_COLUMN_CANDIDATES:
        if col in gdf.columns:
            return col
    for col in gdf.columns:
        if isinstance(col, str) and (col.endswith("_workplaces_total") or col.endswith("Workplaces")):
            return col
    return None


#: Workplaces published by block; the others are by municipality, too coarse to be added to the people of a cell.
FINE_WORKPLACES = ("lodes_wac_workplaces", "statcan_workplaces")


def fine_workplaces_column(gdf: pd.DataFrame) -> Optional[str]:
    """The workplaces column when its source is finer than the municipality, else None."""
    return next((c for c in FINE_WORKPLACES if c in gdf.columns), None)


# Cache of the global schema names.
_GLOBAL_SCHEMA_FEATURE_NAMES_CACHE: Optional[frozenset[str]] = None


def _global_schema_feature_names() -> frozenset[str]:
    """Feature names of the pycensus global schema, cached."""
    global _GLOBAL_SCHEMA_FEATURE_NAMES_CACHE
    if _GLOBAL_SCHEMA_FEATURE_NAMES_CACHE is None:
        from pycensus.canonical import GLOBAL_SCHEMA_PATH as schema_path
        with open(schema_path, encoding="utf-8") as f:
            entries = json.load(f)
        _GLOBAL_SCHEMA_FEATURE_NAMES_CACHE = frozenset(entry["feature_name"] for entry in entries)
    return _GLOBAL_SCHEMA_FEATURE_NAMES_CACHE


# Bare `population` is WorldPop on the grid, so census population stays prefixed.
_RENAME_EXCLUDED_CANONICAL_NAMES = frozenset({"population"})


def _rename_canonical_columns(gdf: pd.DataFrame) -> pd.DataFrame:
    """Rename prefixed columns that are global-schema features to the bare name; call once per join.

    `population` and names already present stay prefixed; election columns are always bare.
    Records each source prefix, adds the global-named copies and sanitizes.

    Args:
        gdf: Cells or polygons with prefixed census columns.

    Returns:
        The renamed frame.
    """
    canonical = _global_schema_feature_names() - _RENAME_EXCLUDED_CANONICAL_NAMES
    rename_map: dict[str, str] = {}
    for col in gdf.columns:
        if not isinstance(col, str):
            continue
        prefix = next((p for p in CENSUS_COLUMN_PREFIXES if col.startswith(p)), None)
        if prefix is None:
            continue
        bare = col[len(prefix):]
        if bare not in canonical and not bare.startswith("elec_"):  # election columns are comparable: always bare
            continue
        if bare in gdf.columns or bare in rename_map.values():
            print(
                f"[pipeline] _rename_canonical_columns: keeping {col!r} prefixed -- "
                f"{bare!r} already exists on this grid (expected for 'population': the grid's "
                "own WorldPop-derived population predates the census join)"
            )
            continue
        rename_map[col] = bare
    if rename_map:
        from transitlos.map import build as _mb

        for _old, _bare in rename_map.items():
            _mb.BARE_COLUMN_SOURCE_PREFIX[_bare] = _old[: len(_old) - len(_bare)]
        if _mb.BARE_COLUMN_SOURCE_FILE:
            Path(_mb.BARE_COLUMN_SOURCE_FILE).parent.mkdir(parents=True, exist_ok=True)
            Path(_mb.BARE_COLUMN_SOURCE_FILE).write_text(json.dumps(_mb.BARE_COLUMN_SOURCE_PREFIX))
    gdf = gdf.rename(columns=rename_map) if rename_map else gdf
    # A local name with a global twin keeps both.
    from pycensus.global_names import add_global_names

    # shares of the residents: census counts over the census population, not over the grid's own (WorldPop until `_finalize_population_columns`)
    census = _census_population_column(gdf)
    if census is None or census == "population" or "population" not in gdf.columns:
        return _sanitize_census_columns(add_global_names(gdf))
    own = gdf["population"].copy()
    gdf["population"] = gdf[census].to_numpy(dtype=float)
    gdf = add_global_names(gdf)
    gdf["population"] = own
    return _sanitize_census_columns(gdf)


def _source_population_column(frames: list) -> str | None:
    """Population column of one source shared by all `frames`, or None."""
    common = None
    for f in frames:
        cols = {c for c in f.columns if str(c).endswith("population") and not str(c).startswith(("worldpop", "population")) and str(c) != "population"}
        common = cols if common is None else common & cols
    if not common:  # single source: bare `population`
        return "population" if all("population" in f.columns for f in frames) else None
    order = [pf for pf in CENSUS_COLUMN_PREFIXES]
    return sorted(common, key=lambda c: next((i for i, pf in enumerate(order) if str(c).startswith(pf)), 99))[0]


def _register_relative_fields(city_dir: Path) -> None:
    """Register intensive columns with the map builder, stored in `results/rate_columns.json`."""
    from transitlos.map import build as _map_build

    f = Path(city_dir) / "results" / "rate_columns.json"
    try:
        import pyarrow.parquet as pq

        names = pq.read_schema(Path(city_dir) / "results" / "metro" / "h3_grid.parquet").names
    except Exception:
        names = []
    for c in names:
        low = c.lower()
        if (low.startswith("elec_") and not low.endswith("_total_votes")) or low.startswith("ushs_") \
                or ("serpavi" in low and "_n_" not in low) or any(k in low for k in ("tourist_", "netmig_", "valor_tasado", "ine_eustat_income")) \
                or ("_emal_" in low and "deposits" not in low) or "realpricesalem2" in low or "realpricepresalem2" in low or "realrentm2" in low \
                or low.startswith("ine_eustat_dwelling") and low.endswith(("share", "avgage", "avguseful", "avgusefularea")):
            _RATE_COLUMNS.add(c)
    if _RATE_COLUMNS:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(sorted(_RATE_COLUMNS)))
    elif f.is_file():
        _RATE_COLUMNS.update(json.loads(f.read_text()))
    _map_build.register_relative_fields(_RATE_COLUMNS)


def _sanitize_census_columns(gdf: pd.DataFrame) -> pd.DataFrame:
    """Drop all-empty census columns and blank negative incomes, rents, prices and values."""
    if not hasattr(gdf, "isna"):  # polars grid: nothing to do
        return gdf
    census = [c for c in _census_columns(gdf) if c in gdf.columns and c != "population"]
    empty = [c for c in census if gdf[c].isna().all()]
    if empty:
        print(f"[pipeline] dropping {len(empty)} all-empty census column(s): {empty[:8]}{' ...' if len(empty) > 8 else ''}")
        gdf = gdf.drop(columns=empty)
    for c in census:
        low = c.lower()
        if c in gdf.columns and any(k in low for k in ("income", "rent", "price", "value")) and not any(k in low for k in ("cagr", "change", "growth", "gini", "share", "ratio")):
            col = gdf[c]
            if pd.api.types.is_numeric_dtype(col) and (col < 0).any():
                gdf[c] = col.where(col >= 0)
    return gdf


def _set_bare_source_file(city_dir: Path) -> None:
    """Point the map builder at the city's `results/bare_column_sources.json`."""
    from transitlos.map import build as _mb

    _mb.BARE_COLUMN_SOURCE_PREFIX.clear()
    _mb.BARE_COLUMN_SOURCE_FILE = str(Path(city_dir) / "results" / "bare_column_sources.json")


def _census_columns(gdf: pd.DataFrame) -> list[str]:
    """Census columns, prefixed or bare; bare `population` excluded (it is WorldPop)."""
    canonical = _global_schema_feature_names() - _RENAME_EXCLUDED_CANONICAL_NAMES
    return [
        c
        for c in gdf.columns
        if isinstance(c, str) and (c.startswith(CENSUS_COLUMN_PREFIXES) or c in canonical or c in US_LAST_ELECTION_COLUMNS or c.startswith("elec_"))
    ]


def _population_column(gdf: pd.DataFrame) -> Optional[str]:
    """Resident count column: `population`, else `<prefix>population`, else None."""
    for col in ("population", *(f"{prefix}population" for prefix in CENSUS_COLUMN_PREFIXES)):
        if col in gdf.columns:
            return col
    return None


def _worldpop_population_column(gdf: pd.DataFrame) -> Optional[str]:
    """WorldPop population column, or None."""
    for col in ("population_worldpop", "worldpop_population_map_source", "population"):
        if col in gdf.columns:
            return col
    return None


def population_filter_column(gdf: pd.DataFrame) -> Optional[str]:
    """Column deciding whether a unit is shown: population+workplaces, else population, else None."""
    if POP_WORKPLACES_TOTAL_COLUMN in gdf.columns:
        return POP_WORKPLACES_TOTAL_COLUMN
    return _population_column(gdf)


def development_density_column(gdf: pd.DataFrame) -> str:
    """Density of `equity_flag`: population+workplaces when present, else `pop_density`."""
    if POP_WORKPLACES_DENSITY_COLUMN in gdf.columns:
        return POP_WORKPLACES_DENSITY_COLUMN
    return "pop_density"

# Weight columns of the cross-city ranking: absolute counts with global-schema names.
# A column no city has is not offered.
WEIGHT_COLUMN_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("population", "Population"),
    ("households", "Households"),
    ("adultPopulation", "Adult population"),
    ("femalePopulation", "Female population"),
    ("malePopulation", "Male population"),
    ("under18Population", "Population under 18"),
    ("over65Population", "Population over 65"),
    ("urbanPopulation", "Urban population"),
    ("cars", "Cars"),
    ("educationPrimaryOrLessPopulation", "Population, primary education or less"),
    ("educationSecondaryPopulation", "Population, secondary education"),
    ("educationUniversityPopulation", "Population, university education"),
    ("educationOtherTertiaryPopulation", "Population, other tertiary education"),
    ("laborForce", "Labor force"),
    ("employedResidents", "Employed residents"),
    ("unemployedResidents", "Unemployed residents"),
    ("workplaces", "Workplaces"),
    ("carCommuters", "Car commuters"),
    ("publicTransportCommuters", "Public transport commuters"),
    ("walkCommuters", "Walk commuters"),
    ("bikeCommuters", "Bike commuters"),
    ("motorcycleCommuters", "Motorcycle commuters"),
    ("motorcycleHouseholds", "Motorcycle households"),
    ("bicycleHouseholds", "Bicycle households"),
    ("carHouseholds", "Car households"),
    ("twoCarHouseholds", "Two-car households"),
    ("povertyPopulation", "Poverty population"),
    ("foreignBornPopulation", "Foreign-born population"),
    ("ethnoculturalMinority", "Minority-ethnicity population"),
    ("religiousPopulation", "Religious population"),
    ("minorityReligionPopulation", "Minority-religion population"),
    ("populationAndWorkplaces", "Population and workplaces"),
    ("worldpop_malePopulation", "Male population (WorldPop)"),
    ("worldpop_femalePopulation", "Female population (WorldPop)"),
    ("worldpop_under18Population", "Population under 18 (WorldPop)"),
    ("worldpop_over65Population", "Population over 65 (WorldPop)"),
    ("worldpop_adultPopulation", "Adult population (WorldPop)"),
    ("worldpop_urbanPopulation", "Urban population (WorldPop)"),
    ("worldpop_residents", "Residents (WorldPop)"),
)
assert all(
    not any(s in col.lower() for s in _CENSUS_RATE_SUBSTRINGS)
    and col not in SHARE_COLUMNS
    and col not in RATE_SOURCE_COLUMNS
    for col, _label in WEIGHT_COLUMN_CANDIDATES
), "WEIGHT_COLUMN_CANDIDATES must only contain real absolute counts, never a rate/share column"


def _register_schema_rates(country: str, source: str, prefix: str) -> None:
    """Mark the mean, median, index and percentage features of a schema as rates."""
    from pycensus.naming import source_features

    feats = source_features(country, source)
    _RATE_COLUMNS.update(prefix + e["feature_name"] for e in feats if e.get("type") in ("mean", "median", "index", "percentage"))


# Census population column per country, null where no polygon covers a cell (drives the WorldPop gap-fill).
# DEU is the admin polygons, not the Zensus grid; CHN has no census join.
CENSUS_WORLDPOP_GAPFILL_POPULATION_COLUMN: dict[str, str] = {
    "USA": "acs5_population",
    "MEX": "inegi_population",
    "ESP": "ine_population",
    "DEU": "destatis_population",
    "ISR": "cbs_population",
    "CAN": "statcan_population",
    "AND": "estadisticaad_population",
    "TWN": "moi_population",
    "CHL": "ine_cl_population",
}


def _vote_weight_column(col: str, columns: list) -> Optional[str]:
    """Total-votes column that weights an election share column, or None."""
    for suffix in ("_left_share", "_right_share", "_other_share", "_democrat_share", "_republican_share", "_turnout_rate"):
        if col.endswith(suffix) or ("_party_" in col and col.endswith("_share")):
            head = col.split("_party_")[0] if "_party_" in col else col[: -len(suffix)]
            w = f"{head}_total_votes"
            return w if w in columns else None
    return None
