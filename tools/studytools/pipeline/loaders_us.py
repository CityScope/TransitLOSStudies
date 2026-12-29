"""US decennial (DHC) race, sex and age join."""
from __future__ import annotations

from pathlib import Path
import geopandas as gpd

from .census_join import (
    _join_polygon_stats,
)


# Decennial DHC full counts (ACS has no race breakdown).
DHC_KEEP_COLUMNS = {
    "dhc_population",  # denominator for the race/ethnicity shares below
    "dhc_whitePopulation",
    "dhc_blackPopulation",
    "dhc_asianPopulation",
    "dhc_nativePopulation",
    "dhc_otherRacePopulation",
    "dhc_hispanicPopulation",
    # sex (P12)
    "dhc_malePopulation",
    "dhc_femalePopulation",
    # under 18 (P12)
    "dhc_under18Population",
    # 65+ (P12)
    "dhc_over65Population",
    # ages 18-64, housing units, non-white (P3)
    "dhc_age18to64Population",
    "dhc_housingUnits",
    "dhc_nonwhitePopulation",
}


def _join_race(
    h3_grid: gpd.GeoDataFrame,
    aoi: gpd.GeoDataFrame,
    states: tuple[str, ...],
    cache_dir: Path,
    country: str = "USA",
) -> gpd.GeoDataFrame:
    """Join decennial DHC counts (`DHC_KEEP_COLUMNS`) onto `h3_grid`; unchanged for countries other than USA."""
    if country != "USA":
        print(f"[pipeline] no race/ethnicity census source for country={country!r} -- skipping race join")
        return h3_grid
    from pycensus.clients.us_census import dhc

    # DHC reaches block level; finest first.
    return _join_polygon_stats(
        h3_grid, aoi, states, ("block", "blockgroup", "tract", "place", "county"), cache_dir, dhc.load, DHC_KEEP_COLUMNS, "dhc_"
    )
