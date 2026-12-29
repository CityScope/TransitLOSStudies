"""Building footprints and heights of a city's core (``core.gpkg``) as map tiles.

    python scoring/build_buildings.py <city> [<city> ...]     # <city>/map_tiles/buildings/buildings.pmtiles

Footprints from the most local source (``pygeofeatures.buildings``)."""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd

HERE = Path(__file__).resolve().parents[1]
ISO3 = {"andorra": "AND", "beerseba": "ISR", "boston": "USA", "concepcion": "CHL", "gipuzkoa": "ESP", "guadalajara": "MEX", "hamburg": "DEU",
        "san_francisco": "USA", "shanghai": "CHN", "taipei": "TWN", "toronto": "CAN"}


# deep valleys: GlobalBuildingAtlas heights are far too low, corrected with OSM
OSM_HEIGHT_CITIES = {"andorra": "andorra.osm.pbf"}


def build(city: str) -> dict:
    """Write the building tiles of one city; returns a summary."""
    from fancymaps.tiles.buildings import write_building_tiles
    from pygeofeatures import buildings
    from pygeofeatures.buildings.worldwide import osm_heights

    aoi = gpd.read_file(HERE / city / "core.gpkg")
    # the US source (NSI) has points, not footprints
    b = buildings.load_buildings(ISO3[city], aoi, sources=[] if ISO3[city] == "USA" else None)
    if city in OSM_HEIGHT_CITIES:
        pbf = HERE.parent / "cache" / "osm" / OSM_HEIGHT_CITIES[city]
        b = osm_heights.correct_heights(b, osm_heights.load(pbf))
    out = write_building_tiles(b, HERE / city / "map_tiles" / "buildings", min_zoom=14)
    return {"city": city, "buildings": len(b), "height_known": float(b["height_m"].notna().mean()) if "height_m" in b else 0.0, "file": str(out),
            "mb": round(out.stat().st_size / 1e6, 1)}


if __name__ == "__main__":
    for c in sys.argv[1:]:
        print(build(c), flush=True)
