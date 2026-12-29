"""Official coarser area of every outcome unit, for ``build_cities_data.py``: ``<city>/scoring/fit/areas.parquet`` (GEOID, area).

    python scoring/make_areas.py [city ...]

Boston, San Francisco: census tract. Concepcion: census zone. Toronto: official neighbourhood of the centroid. Other units are already coarse."""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
PREFIX = {"boston": (12, 11), "san_francisco": (12, 11), "concepcion": (14, 11)}   # city: (code width, prefix length)


def toronto(geoids: pd.Series, geom: gpd.GeoSeries) -> pd.Series:
    """Neighbourhood of each dissemination area."""
    from pycensus.clients.toronto import loader

    nb = loader.load(level="neighbourhood").to_crs(3347)
    pts = gpd.GeoDataFrame({"GEOID": geoids.to_numpy()}, geometry=geom.to_crs(3347).centroid.to_numpy(), crs=3347)
    j = gpd.sjoin(pts, nb[[nb.columns[0], "geometry"]].rename(columns={nb.columns[0]: "area"}), how="left", predicate="within")
    return j.drop_duplicates("GEOID").set_index("GEOID")["area"].reindex(geoids.to_numpy()).astype(str).where(lambda s: s != "nan").set_axis(geoids.index)


def main() -> None:
    """Write the areas of the cities."""
    for city in sys.argv[1:] or [*PREFIX, "toronto"]:
        g = gpd.read_parquet(HERE / city / "results" / "outcomes.parquet", columns=["GEOID", "geometry"]).drop_duplicates("GEOID")
        ids = g["GEOID"].astype(str)
        if city in PREFIX:
            width, k = PREFIX[city]
            code = ids.astype(float).astype("int64").astype(str).str.zfill(width) if city == "concepcion" else ids
            area = code.str[:k]
        else:
            area = toronto(ids, g.geometry)
        pd.DataFrame({"GEOID": ids.to_numpy(), "area": area.to_numpy()}).to_parquet(HERE / city / "scoring" / "fit" / "areas.parquet")
        print(city, len(ids), "->", area.nunique())


if __name__ == "__main__":
    main()
