"""The "core" boundary of a city, to split results into core and metro.

US: the Census `place` of the city name. Elsewhere: the OSM administrative polygon; a point answer from Nominatim is never used,
since no H3 cell centroid falls inside it.
"""

from __future__ import annotations

import os
from pathlib import Path

import geopandas as gpd
from pycensus.clients.us_census.constants import GEOMETRY_FUNCS


# geocoded boundaries, in the shared cache (`STUDY_CACHE_DIR`, default TransitLOSStudies/cache)
_CACHE_DIR = Path(os.environ.get("STUDY_CACHE_DIR") or Path(__file__).resolve().parents[2] / "cache") / "core_boundaries"


def _geocode_admin_polygon(query: str, limit: int = 10, retries: int = 4) -> gpd.GeoDataFrame:
    """The boundary polygon of `query`: Nominatim (cached in `core_boundaries/`, so the split is stable), else the OSM extract."""
    from geohierarchy.geocoding import get_city_geometry

    try:
        return get_city_geometry(query, cache_dir=_CACHE_DIR, limit=limit, attempts=retries)
    except (ValueError, RuntimeError) as exc:
        gdf = _extract_admin_polygon(query)
        if gdf is None:
            raise exc
        import hashlib

        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        gdf.to_file(_CACHE_DIR / (hashlib.sha1(query.encode("utf-8")).hexdigest()[:16] + ".geojson"), driver="GeoJSON")
        return gdf


def _extract_admin_polygon(query: str) -> gpd.GeoDataFrame | None:
    """The OSM-extract admin area (level 8, else 7 / 9) with the name of a point-only place, or None."""
    from geohierarchy.geocoding import _nominatim_get   # throttled to one request per second
    from pygeofeatures.osm import admin_boundary

    try:
        hit = _nominatim_get("search", {"q": query, "format": "jsonv2", "limit": 1}).json()
        if not hit:
            return None
        found = admin_boundary(float(hit[0]["lat"]), float(hit[0]["lon"]), hit[0]["display_name"].split(",")[0])
    except Exception:  # noqa: BLE001 -- the caller raises its own error
        return None
    if found is None:
        return None
    return found.assign(display_name=[f"{n} (OSM relation {i})" for n, i in zip(found["name"], found["osm_id"])])[["display_name", "geometry"]]


def resolve_core_boundary(
    city_name: str,
    is_us: bool,
    state: str | None = None,
    year: int = 2023,
    geocode_name: str | None = None,
    core_file: "str | Path | None" = None,
) -> gpd.GeoDataFrame:
    """Resolve a city's core-boundary polygon; an existing `core_file` wins over any lookup.

    Args:
        city_name: Plain place name for US cities (e.g. `"Boston"`).
        is_us: Census `place` boundaries (True) or OSM admin boundaries (False).
        state: US state (abbreviation, name or FIPS); required when `is_us`.
        year: Vintage year of the Census places.
        geocode_name: Nominatim query for non-US cities; defaults to `city_name`.

    Returns:
        GeoDataFrame (EPSG:4326) of the core boundary.

    Raises:
        ValueError: No matching US place, `state` missing, or no polygon found.
    """
    if core_file is not None and Path(core_file).is_file():
        return gpd.read_file(core_file).to_crs(4326).reset_index(drop=True)
    if is_us:
        if state is None:
            raise ValueError("state is required to resolve a US city's Census place boundary.")
        places = GEOMETRY_FUNCS["place"](state=state, year=year)
        match = places[places["NAME"].str.lower() == city_name.strip().lower()]
        if match.empty:
            match = places[places["NAME"].str.lower().str.contains(city_name.strip().lower())]
        if match.empty:
            raise ValueError(f"No Census place found matching {city_name!r} in state {state!r}.")
        return match.to_crs(4326).reset_index(drop=True)

    return _geocode_admin_polygon(geocode_name or city_name).to_crs(4326)
