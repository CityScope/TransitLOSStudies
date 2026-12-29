"""Elevation tiles of a city (Copernicus GLO-30 from OpenTopography): ``<city>/map_tiles/terrain/{z}/{x}/{y}.png``.

    python scoring/build_terrain.py <city> [<city> ...]

Terrarium PNG, zoom 7-11. Key "opentopography" in ~/.config/ptlos/api_keys.json. One city at a time with a pause (rate limit)."""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import geopandas as gpd

HERE = Path(__file__).resolve().parents[1]
PAUSE_S = 5.0   # between cities


def build(city: str, zmin: int = 7, zmax: int = 11, margin: float = 0.15) -> dict:
    """Write the terrain tiles of one city.

    Args:
        city: City folder name.
        zmin: Lowest zoom.
        zmax: Highest zoom.
        margin: Extra around the core's bounds, as a fraction of its size.

    Returns:
        Summary of the tiles.
    """
    from pygeofeatures import terrain as pdem

    core = gpd.read_file(HERE / city / "core.gpkg")
    dem = pdem.load(core, margin=margin)   # one request, cached
    w, s, e, n = core.to_crs(4326).total_bounds
    dx, dy = (e - w) * margin, (n - s) * margin
    out = HERE / city / "map_tiles" / "terrain"
    shutil.rmtree(out, ignore_errors=True)
    res = pdem.write_terrarium_tiles(dem, out, (w - dx, s - dy, e + dx, n + dy), zmin, zmax)
    (out / "meta.json").write_text(json.dumps({"bounds": [round(w - dx, 5), round(s - dy, 5), round(e + dx, 5), round(n + dy, 5)], "minzoom": zmin, "maxzoom": zmax}))   # the page asks only for tiles inside the bounds
    return {"city": city, "dem_mb": round(dem.stat().st_size / 1e6, 1), **res}


if __name__ == "__main__":
    for i, c in enumerate(sys.argv[1:]):
        if i:
            time.sleep(PAUSE_S)
        print(build(c), flush=True)
