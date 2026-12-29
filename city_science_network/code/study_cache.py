"""The shared cache (`studytools.cache`, default folder `TransitLOSStudies/cache`) for the city study."""

from __future__ import annotations

from pathlib import Path

from studytools import cache as _m

STUDY = "city"
DEFAULT_CACHE_DIR = _m.DEFAULT_CACHE_DIR
resolve_cache_dir = _m.resolve_cache_dir
osm_dir = _m.osm_dir
worldpop_dir = _m.worldpop_dir


def pycensus_dir(cache: str | Path) -> Path:
    """pycensus cache folder of the city study."""
    return _m.pycensus_dir(cache, STUDY)


def apply_env(cache: str | Path) -> None:
    """Set the cache environment variables for the city study."""
    _m.apply_env(cache, STUDY)
