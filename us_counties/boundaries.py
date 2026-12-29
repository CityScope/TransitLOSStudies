"""State, county and place boundaries with their population: ``cache/us_boundaries/<State>/{state,county,place}.geoparquet`` (Census Bureau, downloaded when missing).

    python boundaries.py [State ...]      # default: every state
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_state import ABBR, BOUNDARIES  # noqa: E402

LEVELS = ("state", "county", "place")


def download(state: str, level: str) -> gpd.GeoDataFrame:
    """``GEOID, population, geometry`` of one level of a state."""
    from pycensus.clients.us_census.api import fetch_variables
    from pycensus.clients.us_census.constants import GEOMETRY_FUNCS

    if level == "state":
        g = GEOMETRY_FUNCS[level](year=2023)
        g = g[g["STUSPS"] == ABBR[state]]
    else:
        g = GEOMETRY_FUNCS[level](state=ABBR[state], year=2023)
    p = fetch_variables("dec/dhc", 2020, level, ABBR[state], ["P1_001N"]).to_pandas().rename(columns={"P1_001N": "population"})
    return g[["GEOID", "geometry"]].merge(p[["GEOID", "population"]], on="GEOID", how="left")


def main(states: list[str]) -> None:
    """Downloads the missing boundary files of ``states`` (all if empty)."""
    for state in states or list(ABBR):
        folder = BOUNDARIES / state.replace(" ", "")
        folder.mkdir(parents=True, exist_ok=True)
        for level in LEVELS:
            f = folder / f"{level}.geoparquet"
            if not f.is_file():
                download(state, level).to_parquet(f)


if __name__ == "__main__":
    main(sys.argv[1:])
