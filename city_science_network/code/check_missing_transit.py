"""Check a city's feeds for missing routes and frequencies (`pyGTFSHandler.downloaders.utils.coverage_check`).

    python -m code.check_missing_transit [city ...] [--no-osm] [--cache DIR]     # no city = all eleven

Writes `<city>/checks/missing_transit.json`, a work list; see section 7 of
`pyGTFSHandler/docs/methodology/new_area_gtfs_agent_guide.md`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CITIES = ["andorra", "beerseba", "boston", "concepcion", "gipuzkoa", "guadalajara", "hamburg", "san_francisco", "shanghai", "taipei", "toronto"]


def check_city(city: str, use_osm: bool = True, cache: str | None = None) -> dict:
    """Coverage check of one city's feeds inside its official metro area.

    Args:
        city: City key.
        use_osm: Also compare with the city's OSM extract (downloaded from Geofabrik if missing).
        cache: Folder for the parsed OSM; None for no cache folder.

    Returns:
        The report of ``coverage_check.run_check``, plus ``underserved_clusters`` when a res-7 result file exists.
    """
    from code.city_config import CITY_CONFIGS
    from code.gtfs_fetch import GEOFABRIK_PBF
    import geopandas as gpd
    from pyGTFSHandler.downloaders.utils import coverage_check as cc
    from pygeofeatures.osm import fetch_extract

    folder = ROOT / city
    feeds = sorted(p for p in (folder / "gtfs").iterdir() if (p / "routes.txt").is_file())
    area = gpd.read_file(folder / "metro_official.gpkg").to_crs(4326)
    w, s, e, n = area.total_bounds
    osm_pbf = None
    if use_osm:
        pbf_name = CITY_CONFIGS[city].pbf_filename
        from studytools.cache import osm_dir
        from studytools.cache import resolve_cache_dir

        osm_pbf = osm_dir(resolve_cache_dir()) / pbf_name
        if not osm_pbf.is_file():   # the same extract the street network uses
            fetch_extract(GEOFABRIK_PBF[pbf_name], osm_pbf)
    rep = cc.run_check(feeds, (s, w, n, e), osm_pbf=osm_pbf, cache=cache)
    cells_file = folder / "results" / "downloads" / "h3_res7.parquet"
    if cells_file.is_file():
        cc.add_underserved(rep, cells_file, area, feeds, osm_pbf=osm_pbf, bbox=(s, w, n, e), cache=cache)
    return rep


def main() -> int:
    """Check the cities given on the command line and write their reports."""
    ap = argparse.ArgumentParser()
    ap.add_argument("cities", nargs="*")
    ap.add_argument("--no-osm", action="store_true")
    ap.add_argument("--cache", default=None, help="parsed-OSM cache folder (default: the shared TransitLOSStudies/cache/osm/coverage_check)")
    a = ap.parse_args()
    cache = a.cache or str(ROOT.parent / "cache" / "osm" / "coverage_check")
    for c in a.cities or CITIES:
        rep = check_city(c, not a.no_osm, cache)
        out = ROOT / c / "checks"
        out.mkdir(exist_ok=True)
        (out / "missing_transit.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        print(c, rep["summary"], "clusters:", len(rep.get("underserved_clusters", [])), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
