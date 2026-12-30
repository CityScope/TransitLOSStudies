"""What the drawn outlines of the study areas need (``geohierarchy.outlines``): the covered cells and the cut-out of the one city whose area follows a border."""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import shapely
from geohierarchy import outlines

_NE = Path(__file__).resolve().parents[2] / "cache" / "natural_earth" / "ne_10m_admin_0_countries.shp"
CUT = "beerseba"
_cut = {}


def city_cut(city: str) -> shapely.Geometry | None:
    """The land left out of the outlines of ``city`` (EPSG:4326, loaded once), or None."""
    if city != CUT:
        return None
    if "g" not in _cut:
        ne = gpd.read_file(_NE)
        _cut["g"] = ne[ne["NAME"].eq("Palestine")].to_crs(4326).union_all().buffer(0)
    return _cut["g"]


def land_cover(city_dir: str | Path, res: int = 8) -> shapely.Geometry | None:
    """The res-``res`` cells the city's cell file covers, as one geometry (EPSG:4326), or None when the city has no cell file."""
    import h3
    import numpy as np

    f = Path(city_dir) / "web" / Path(city_dir).name / "cell_h3.bin"
    return outlines.cells_cover((h3.int_to_str(int(x)) for x in np.unique(np.fromfile(f, np.int64))), res) if f.is_file() else None
