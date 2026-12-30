"""Checkpoint of the map inputs, written to `results/map_inputs_checkpoint/`."""
from __future__ import annotations

from pathlib import Path
from typing import Optional
import geopandas as gpd
import numpy as np
import pandas as pd


def _map_inputs_checkpoint_dir(city_dir: Path) -> Path:
    """Checkpoint folder of the city."""
    return Path(city_dir) / "results" / "map_inputs_checkpoint"


def _write_map_inputs_checkpoint(
    city_dir: Path,
    h3_by_resolution: dict[int, gpd.GeoDataFrame],
    census_by_level: Optional[dict[str, gpd.GeoDataFrame]],
    routes_lines_gdf: gpd.GeoDataFrame,
    stats_h3_resolution: int,
    stats_core_mask: np.ndarray,
) -> None:
    """Cache the map inputs as geoparquet for style-only rebuilds, replacing the old ones.

    Args:
        city_dir: City folder.
        h3_by_resolution: Cells per H3 resolution.
        census_by_level: Polygons per census level, or None.
        routes_lines_gdf: Route lines.
        stats_h3_resolution: Resolution of the statistics.
        stats_core_mask: Core mask of that resolution's cells.
    """
    out_dir = _map_inputs_checkpoint_dir(city_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.parquet"):
        old.unlink()

    for res, gdf in h3_by_resolution.items():
        gdf = gdf.copy()
        if res == stats_h3_resolution:
            gdf["_stats_core"] = np.asarray(stats_core_mask, dtype=bool)
        gdf.to_parquet(out_dir / f"h3_res{res}.parquet")

    if census_by_level:
        for level, gdf in census_by_level.items():
            gdf.to_parquet(out_dir / f"census_{level}.parquet")

    routes_lines_gdf.to_parquet(out_dir / "routes_lines.parquet")
    (out_dir / "stats_h3_resolution.txt").write_text(str(stats_h3_resolution))


def _read_map_inputs_checkpoint(
    city_dir: Path,
) -> Optional[tuple[dict[int, gpd.GeoDataFrame], Optional[dict[str, gpd.GeoDataFrame]], gpd.GeoDataFrame, gpd.GeoDataFrame, "np.ndarray"]]:
    """Load the checkpoint.

    Returns:
        (h3_by_resolution, census_by_level, stats_grid, routes_lines_gdf, stats_core_mask), or None if incomplete.
    """
    out_dir = _map_inputs_checkpoint_dir(city_dir)
    res_marker = out_dir / "stats_h3_resolution.txt"
    if not res_marker.is_file():
        return None

    stats_h3_resolution = int(res_marker.read_text().strip())
    h3_by_resolution: dict[int, gpd.GeoDataFrame] = {}
    for p in sorted(out_dir.glob("h3_res*.parquet")):
        res = int(p.stem.removeprefix("h3_res"))
        h3_by_resolution[res] = gpd.read_parquet(p)

    if stats_h3_resolution not in h3_by_resolution:
        return None

    stats_grid = h3_by_resolution[stats_h3_resolution]
    if "_stats_core" not in stats_grid.columns:
        return None
    stats_core_mask = stats_grid["_stats_core"].to_numpy()
    stats_grid = stats_grid.drop(columns=["_stats_core"])
    h3_by_resolution[stats_h3_resolution] = stats_grid

    census_by_level: Optional[dict[str, gpd.GeoDataFrame]] = None
    census_paths = sorted(out_dir.glob("census_*.parquet"))
    if census_paths:
        loaded = {p.stem.removeprefix("census_"): gpd.read_parquet(p) for p in census_paths}
        census_by_level = dict(sorted(loaded.items(), key=lambda kv: len(kv[1])))  # coarse to fine: fewer units first

    routes_path = out_dir / "routes_lines.parquet"
    if not routes_path.is_file():
        return None
    routes_lines_gdf = gpd.read_parquet(routes_path)

    return h3_by_resolution, census_by_level, stats_grid, routes_lines_gdf, stats_core_mask


def _map_routes_gdf_for_display(routes_lines_gdf: gpd.GeoDataFrame, city_dir: Path) -> gpd.GeoDataFrame:
    """Routes with a real shape and service on the scored day (``scoring/routes_*.parquet``); the editor draws those without a shape."""
    out = routes_lines_gdf
    if "has_real_shape" in out.columns:
        out = out[out["has_real_shape"]]
    tables = sorted((Path(city_dir) / "scoring").glob("routes_*.parquet"))
    if tables and "route_uid" in out.columns:
        served = set().union(*(pd.read_parquet(f, columns=["route_id"])["route_id"].astype(str) for f in tables))
        out = out[out["route_uid"].astype(str).isin(served)]
    return out
