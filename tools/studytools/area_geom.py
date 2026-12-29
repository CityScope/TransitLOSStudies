"""Outlines of the study areas: ``geohierarchy.outlines``, and the cut-out of the one city whose area follows a border."""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import shapely
from geohierarchy import outlines
from shapely.ops import unary_union

_NE = Path(__file__).resolve().parents[2] / "cache" / "natural_earth" / "ne_10m_admin_0_countries.shp"
CUT = "beerseba"
_cut = {}


def _cutout() -> shapely.Geometry:
    """The cut-out geometry (EPSG:4326), loaded once."""
    if "g" not in _cut:
        ne = gpd.read_file(_NE)
        _cut["g"] = ne[ne["NAME"].eq("Palestine")].to_crs(4326).union_all().buffer(0)
    return _cut["g"]


def _cut_piece(geom: shapely.Geometry) -> shapely.Geometry:
    """One polygon without holes of the area without the cut-out."""
    g = shapely.make_valid(geom).difference(_cutout())
    if len(getattr(g, "geoms", [g])) > 1:
        hull = shapely.concave_hull(g.simplify(0.0005), ratio=0.5, allow_holes=False)
        g = unary_union([g, hull]).buffer(0.012).buffer(-0.012).difference(_cutout())
        g = outlines.largest(outlines.largest(g).simplify(0.0015).difference(_cutout()))
    g = outlines.largest(g)
    return outlines.largest(shapely.Polygon(g.exterior).difference(_cutout())) if getattr(g, "interiors", None) else g


def one_piece(geom: shapely.Geometry, city: str = "") -> shapely.Geometry:
    """One polygon without holes or separate parts."""
    return _cut_piece(geom) if city == CUT else outlines.one_piece(geom)


def outline_geom(geom: shapely.Geometry, city: str = "") -> shapely.Geometry:
    """The area as it is drawn on the map; the city with the cut-out keeps its one joined polygon."""
    return _cut_piece(geom) if city == CUT else outlines.outline(geom)


def land_cover(city_dir: str | Path, res: int = 8) -> shapely.Geometry | None:
    """The res-``res`` cells the city's cell file covers, as one geometry (EPSG:4326), or None when the city has no cell file."""
    import h3
    import numpy as np

    f = Path(city_dir) / "web" / Path(city_dir).name / "cell_h3.bin"
    return outlines.cells_cover((h3.int_to_str(int(x)) for x in np.unique(np.fromfile(f, np.int64))), res) if f.is_file() else None


def land_outline(geom: shapely.Geometry, land: shapely.Geometry | None, city: str = "") -> shapely.Geometry:
    """A legal area as drawn (``geohierarchy.outlines.land_outline``)."""
    return _cut_piece(geom) if city == CUT else outlines.land_outline(geom, land)
