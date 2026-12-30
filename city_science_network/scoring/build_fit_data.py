"""Fit data of the cities (``studytools.fit_data``) with their OpenStreetMap extracts.

    python scoring/build_fit_data.py [city ...]      # <city>/scoring/fit/; default: every city with an outcome table"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "tools")]
os.environ["STUDY_ROOT"] = str(HERE)


def main() -> None:
    """Build the cities on the command line."""
    from code.city_config import CITY_CONFIGS
    from studytools import fit_data
    from studytools.cache import osm_dir, resolve_cache_dir

    for city in sys.argv[1:] or sorted(p.parents[1].name for p in HERE.glob("*/results/outcomes.parquet")):
        pbf = osm_dir(resolve_cache_dir()) / CITY_CONFIGS[city].pbf_filename
        fit_data.build(city, pbf if pbf.is_file() else None)


if __name__ == "__main__":
    main()
