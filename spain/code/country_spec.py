"""Spain for the nation-wide map steps of ``transitlos.country``: its levels, feeds, service day, search reach and names.

    from country_spec import SPAIN
    SPAIN.finished(), SPAIN.downloads("28"), ...
"""
from __future__ import annotations

import functools
import os
from pathlib import Path

# Each feed uses its usual weekday nearest this day (also used to compare two copies of a feed).
# Check: python -m pyGTFSHandler.service_day data/gtfs_dirs 2026-09-15 2026-12-20
os.environ.setdefault("PTLOS_ANALYSIS_DATE", "2026-10-28")
os.environ.setdefault("PTLOS_DEDUPE_TOL_M", "30")   # the national feeds export one line twice with stops a few metres apart

from competition import routes_with_competitors  # noqa: E402
from transitlos.country.spec import CountrySpec  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
CACHE = HERE.parent / "cache"
STREETS = CACHE / "derived" / "streets_spain_res10.parquet"      # pygeofeatures.transport.streets of the Spain extract
CCAA = {"Andalucía": "04 11 14 18 21 23 29 41", "Aragón": "22 44 50", "Asturias": "33", "Illes Balears": "07", "Canarias": "35 38", "Cantabria": "39",
        "Castilla y León": "05 09 24 34 37 40 42 47 49", "Castilla-La Mancha": "02 13 16 19 45", "Cataluña": "08 17 25 43", "Comunitat Valenciana": "03 12 46",
        "Extremadura": "06 10", "Galicia": "15 27 32 36", "Comunidad de Madrid": "28", "Región de Murcia": "30", "Navarra": "31", "País Vasco": "01 20 48", "La Rioja": "26",
        "Ceuta": "51", "Melilla": "52"}

SPAIN = CountrySpec(
    country="spain", iso3="ESP", root=HERE, first_level={code: name for name, codes in CCAA.items() for code in codes.split()},
    season=("2026-09-08", "2026-12-18"),      # wide: Zaragoza's bus timetable ends on 5 October while its tram, in the same feed, goes on
    metric_crs=3035, center=(-3.7, 40.2), zoom=5.2,      # the Canary Islands stretch the bounds south-west: open on the peninsula
    levels=("ccaa", "province", "municipality", "section"), section_digits={"municipality": 5, "district": 7}, unit_digits=2, units_folder="provinces", street_simplify_m=30.0,
    codes={"Cantabria": "CNT", "Castilla y León": "CYL", "Castilla-La Mancha": "CLM", "Comunidad de Madrid": "MAD", "Comunitat Valenciana": "VAL", "Illes Balears": "BAL", "La Rioja": "RIO", "País Vasco": "PVA",
         "Región de Murcia": "MUR"},
    names_file=CACHE / "spain_names" / "municipality_names.parquet", metro_cache=CACHE / "pycensus", official_metro=True,
    buildings_cache=CACHE, countries_cache=CACHE, water_files=[CACHE / "derived" / "landuse_spain" / f"{n}_osm_uses.parquet" for n in ("spain", "canary_islands", "ceuta", "melilla")],      # code/landuse.py
    may_compete=functools.partial(routes_with_competitors, HERE / "additional_data" / "province_geometry.geoparquet"),
)
