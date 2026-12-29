"""Zensus squares into cells: counts add up, averages are weighted."""
import geopandas as gpd
import numpy as np
from geohierarchy import GeoHierarchy
from shapely.geometry import box

from studytools.pipeline.loaders_europe import zensus_cells


def test_averages_are_not_added_up():
    """A cell over two squares: counts add up by area, an average is the mean of the squares that publish it, weighted by their households."""
    def m(x0, x1):
        """Box in metres east of the origin."""
        return box(500000 + x0, 5900000, 500000 + x1, 5900100)

    squares = gpd.GeoDataFrame({"GEOID": ["a", "b", "c"], "households": [30.0, 10.0, np.nan], "homeSizeM2Mean": [80.0, 120.0, np.nan], "ageMean": [40.0, np.nan, np.nan], "_people": [60.0, 20.0, 0.0]},
                               geometry=[m(0, 100), m(100, 200), m(200, 300)], crs=32632).to_crs(4326)
    cells = gpd.GeoDataFrame({"h3_cell": ["left", "right"]}, geometry=[m(0, 200), m(200, 300)], crs=32632).to_crs(4326)
    h = GeoHierarchy(crs=4326)
    h.add_level("c", cells, id_col="h3_cell")
    out = zensus_cells(squares, h, "c", {"homeSizeM2Mean": "households", "ageMean": "population"})
    assert abs(out["households"]["left"] - 40) < 0.1 and out["households"]["right"] == 0
    assert abs(out["homeSizeM2Mean"]["left"] - 90) < 0.1 and np.isnan(out["homeSizeM2Mean"]["right"])
    assert abs(out["ageMean"]["left"] - 40) < 1e-6
