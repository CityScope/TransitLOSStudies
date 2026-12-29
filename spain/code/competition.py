"""Which routes may have competitors in Spain.

By law a domestic bus line is the monopoly of one company. Only buses that leave the country and high-speed trains compete.
"""
from __future__ import annotations

import functools
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from shapely.geometry.base import BaseGeometry

ABROAD_M = 2000.0     # a stop this far from every province is abroad: nearer ones can be ports or errors
HIGH_SPEED_KMH = 100.0   # straight line, first to last stop: high-speed trains of the feeds reach 100 to 200, the other trains at most 87
HIGH_SPEED_TYPE = 101
CRS = 3035
BUS = ((3, 3), (200, 299), (700, 799))   # GTFS route types
RAIL = ((2, 2), (100, 199))


@functools.lru_cache(maxsize=1)
def _country(border: Path) -> BaseGeometry:
    """Spain with ``ABROAD_M`` around it, ready for point tests."""
    import geopandas as gpd
    import shapely

    area = gpd.read_parquet(border, columns=["geometry"]).to_crs(CRS).geometry.simplify(100).buffer(ABROAD_M, quad_segs=4).union_all()
    shapely.prepare(area)
    return area


def _among(kinds: tuple) -> pl.Expr:
    return pl.any_horizontal(pl.col("route_type").is_between(low, high) for low, high in kinds)


def _with_stops_abroad(border: Path, routes: pl.DataFrame) -> set[str]:
    """The ``route_id`` with some stop (``lon``, ``lat``) abroad."""
    import shapely
    from pyproj import Transformer

    calls = routes.select("route_id", "lon", "lat").explode("lon", "lat")
    x, y = Transformer.from_crs(4326, CRS, always_xy=True).transform(calls["lon"].to_numpy(), calls["lat"].to_numpy())
    return set(calls.filter(~shapely.contains_xy(_country(border), x, y))["route_id"])


def routes_with_competitors(border: Path, folder: str) -> set[str]:
    """The routes of a feed that may have competitors: buses that leave Spain and high-speed trains.

    Args:
        border: Polygons whose union is Spain (geoparquet).
        folder: Unzipped feed.

    Returns:
        Their ``route_id``.
    """
    from pyGTFSHandler.utils.feed_metadata import route_facts

    facts = route_facts(folder).drop_nulls("route_type")
    fast = facts.filter(_among(RAIL) & ((pl.col("route_type") == HIGH_SPEED_TYPE) | (pl.col("kmh") >= HIGH_SPEED_KMH)))
    return set(fast["route_id"]) | _with_stops_abroad(border, facts.filter(_among(BUS)))
