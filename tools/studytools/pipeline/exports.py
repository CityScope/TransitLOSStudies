"""Download files of a city (`results/downloads*`), its rescale factors file and GeoPackage export."""
from __future__ import annotations

import gc
import json
import os
import shutil
from pathlib import Path
from typing import Any
from typing import Optional
import geopandas as gpd
import numpy as np
import shapely

from .areas import (
    AREA_FLAG_COLUMNS,
    _add_area_flags,
)
from .base import (
    _h3_cell_centroids,
)


def _export_downloads_single(
    city_dir: Path, h3_by_resolution: dict, census_by_level: Optional[dict], stops: Optional[gpd.GeoDataFrame],
    routes_lines_gdf: Optional[gpd.GeoDataFrame], core_crs: Any, area_unions: dict,
) -> dict:
    """One download set in `results/downloads/`, each row flagged with the areas it belongs to; returns the manifest."""
    downloads_dir = city_dir / "results" / "downloads"
    downloads_dir.mkdir(parents=True, exist_ok=True)
    for old in ("metro", "official", "municipality", "core"):   # per-area folders are not used here
        shutil.rmtree(city_dir / "results" / old / "downloads", ignore_errors=True)
    from concurrent.futures import ThreadPoolExecutor

    def _h3_file(item: tuple) -> None:
        """Write the H3 parquet of one resolution."""
        res, res_gdf = item
        _add_area_flags(res_gdf, area_unions).drop(columns="area_m2", errors="ignore").to_parquet(downloads_dir / f"h3_res{res}.parquet")

    def _census_file(item: tuple) -> None:
        """Write the census parquet of one level with its area flags."""
        level, level_gdf = item
        cen = (level_gdf.geometry.centroid if level_gdf.crs == core_crs else level_gdf.to_crs(core_crs).geometry.centroid)
        cen4326 = gpd.GeoSeries(cen, crs=core_crs).to_crs(4326)
        flagged = level_gdf.copy()
        for k, g in area_unions.items():
            flagged[AREA_FLAG_COLUMNS[k]] = np.asarray(shapely.within(cen4326.to_numpy(), g), dtype=np.int8)
        flagged.to_parquet(downloads_dir / f"census_{level}.parquet")
        del cen, cen4326, flagged

    # Parallel writes, biggest first; CS_EXPORT_WORKERS bounds memory.
    jobs = [(_h3_file, it) for it in sorted(h3_by_resolution.items(), key=lambda kv: -len(kv[1]))] + [(_census_file, it) for it in (census_by_level or {}).items()]
    with ThreadPoolExecutor(max_workers=max(1, int(os.environ.get("CS_EXPORT_WORKERS", "3")))) as pool:
        for fut in [pool.submit(fn, it) for fn, it in jobs]:
            fut.result()
    gc.collect()
    manifest = {
        "scopes": ["all"],
        "h3_resolutions": sorted(h3_by_resolution.keys()),
        "census_levels": list(census_by_level.keys()) if census_by_level else [],
        "has_stops": stops is not None and len(stops) > 0,
        "has_routes": routes_lines_gdf is not None and len(routes_lines_gdf) > 0,
    }
    if manifest["has_stops"]:
        stops.to_parquet(downloads_dir / "stops.parquet")
    if manifest["has_routes"]:
        routes_lines_gdf.to_parquet(downloads_dir / "routes.parquet")
    (city_dir / "results" / "downloads_manifest.json").write_text(json.dumps(manifest))
    return manifest


def _export_downloads(
    city_dir: Path,
    h3_by_resolution: dict,
    census_by_level: Optional[dict],
    stops: Optional[gpd.GeoDataFrame],
    routes_lines_gdf: Optional[gpd.GeoDataFrame],
    core_union: Any,
    core_crs: Any,
    area_unions: Optional[dict] = None,
) -> dict:
    """Write the parquet files of the map's download panel and `results/downloads_manifest.json`; returns the manifest.

    H3 and census rows are split by centroid into the scopes; stops and routes are written once.
    With `area_unions`, a single flagged file set is written instead.
    """
    if area_unions:
        return _export_downloads_single(city_dir, h3_by_resolution, census_by_level, stops, routes_lines_gdf, core_crs, area_unions)
    scopes = ["metro", "official", "municipality", "core"] if area_unions else ["metro", "core"]
    downloads_manifest = {
        "scopes": scopes,
        "h3_resolutions": sorted(h3_by_resolution.keys()),
        "census_levels": list(census_by_level.keys()) if census_by_level else [],
        "has_stops": stops is not None and len(stops) > 0,
        "has_routes": routes_lines_gdf is not None and len(routes_lines_gdf) > 0,
    }
    for scope in scopes:
        (city_dir / "results" / scope / "downloads").mkdir(parents=True, exist_ok=True)
    unions = dict(area_unions) if area_unions else {"core": core_union}   # metro = everything
    for res, res_gdf in h3_by_resolution.items():
        cents = _h3_cell_centroids(res_gdf["h3_cell"])
        for scope in scopes:
            part = res_gdf if scope not in unions or (not area_unions and scope == "metro") else res_gdf[np.asarray(shapely.within(cents, unions[scope]), dtype=bool)]
            part.drop(columns="area_m2", errors="ignore").to_parquet(city_dir / "results" / scope / "downloads" / f"h3_res{res}.parquet")
            del part
    if census_by_level:
        for level, level_gdf in census_by_level.items():
            # Reproject only what is needed and free it at once, to bound memory.
            cen = level_gdf.geometry.centroid if level_gdf.crs == core_crs else level_gdf.to_crs(core_crs).geometry.centroid
            for scope in scopes:
                if scope == "metro" and not area_unions:
                    level_gdf.to_parquet(city_dir / "results" / scope / "downloads" / f"census_{level}.parquet")
                    continue
                u = unions[scope]
                if area_unions and gpd.GeoSeries([u], crs=4326).crs != core_crs:
                    u = gpd.GeoSeries([u], crs=4326).to_crs(core_crs).iloc[0]
                level_gdf[cen.within(u)].to_parquet(city_dir / "results" / scope / "downloads" / f"census_{level}.parquet")
            del cen
            gc.collect()
    downloads_dir = city_dir / "results" / "downloads"
    downloads_dir.mkdir(parents=True, exist_ok=True)
    if downloads_manifest["has_stops"]:
        stops.to_parquet(downloads_dir / "stops.parquet")
    if downloads_manifest["has_routes"]:
        routes_lines_gdf.to_parquet(downloads_dir / "routes.parquet")
    # Separate JSON so `combined_map.py` need not parse map.html.
    (city_dir / "results" / "downloads_manifest.json").write_text(json.dumps(downloads_manifest))
    return downloads_manifest


def _write_rescale_factors(city_dir: Path) -> None:
    """Write `results/rescale_factors.json`, merged with earlier entries (original value = mapped value / column factor)."""
    import json as _json

    from ..h3_population import RESCALE_FACTORS

    f = Path(city_dir) / "results" / "rescale_factors.json"
    old = []
    if f.is_file():
        try:
            old = _json.loads(f.read_text()).get("factors", [])
        except Exception:  # noqa: BLE001
            old = []
    keys = {(r["step"], r["source"], r["what"]) for r in RESCALE_FACTORS}
    rows = [r for r in old if (r["step"], r["source"], r["what"]) not in keys] + list(RESCALE_FACTORS)
    per_col: dict = {}
    for r in rows:
        for c in r.get("columns") or []:
            per_col[c] = per_col.get(c, 1.0) * r["factor"]
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(_json.dumps({"note": "original = value / column_factor", "factors": rows, "column_factor": per_col}, indent=1))


def export_results_gpkg(city_dir: Path) -> list[Path]:
    """Write GeoPackage copies of a city's result parquet layers; returns the paths written (missing inputs skipped)."""
    city_dir = Path(city_dir)
    parquet_files = [
        city_dir / "results" / "access_edges.parquet",
        city_dir / "results" / "core" / "h3_grid.parquet",
        city_dir / "results" / "metro" / "h3_grid.parquet",
    ]
    written = []
    for parquet_path in parquet_files:
        if not parquet_path.is_file():
            print(f"[pipeline] skip (missing): {parquet_path}")
            continue
        gdf = gpd.read_parquet(parquet_path)
        gpkg_path = parquet_path.with_suffix(".gpkg")
        gdf.to_file(gpkg_path, driver="GPKG")
        written.append(gpkg_path)
        print(f"[pipeline] wrote {gpkg_path}")
    return written
