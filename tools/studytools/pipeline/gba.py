"""Population from Global Building Atlas / cadaster built floor area; writes `<city>/results/gba/built_surface_population.json`."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from typing import Iterable
from typing import Optional
import geopandas as gpd
import numpy as np
import pandas as pd

from ..config import CityConfig
from .base import (
    CENSUS_RESIDENTS_COLUMN,
    _census_population_column,
    _h3_cell_centroids,
)
from .census_join import (
    _census_loader_and_levels_for_map,
)
from .loaders_world import (
    _israel_census_loader,
)




GBA_VS_CENSUS_COLUMNS = ("gba_population_overestimation_vs_census", "gba_population_underestimation_vs_census",
                         "gba_overestimation_share", "gba_underestimation_share")


def _add_gba_vs_census(df: Any) -> Any:
    """Add over/underestimation counts and shares of the built-surface population against the census (no-op without both columns)."""
    if df is None or GBA_POPULATION_COLUMN not in df.columns:
        return df
    census_col = CENSUS_RESIDENTS_COLUMN if CENSUS_RESIDENTS_COLUMN in df.columns else _census_population_column(df)
    if census_col is None or census_col == "population":
        return df
    g = np.nan_to_num(pd.to_numeric(df[GBA_POPULATION_COLUMN], errors="coerce").to_numpy(dtype=float))
    c = np.nan_to_num(pd.to_numeric(df[census_col], errors="coerce").to_numpy(dtype=float))
    over, under = np.maximum(0.0, g - c), np.maximum(0.0, c - g)
    df = df.copy()
    df[GBA_VS_CENSUS_COLUMNS[0]], df[GBA_VS_CENSUS_COLUMNS[1]] = over, under
    df[GBA_VS_CENSUS_COLUMNS[2]] = np.where(g != 0, over / np.where(g != 0, g, 1.0), 0.0)
    df[GBA_VS_CENSUS_COLUMNS[3]] = np.where(c != 0, under / np.where(c != 0, c, 1.0), 0.0)
    return df


GBA_POPULATION_COLUMN = "gba_builtSurfacePopulation"


def _gba_cache_root(census_dir: Path) -> Path:
    """Shared cache folder; GBA tiles live in its `gba` subfolder."""
    from ..cache import resolve_cache_dir

    try:
        return Path(resolve_cache_dir())
    except Exception:  # noqa: BLE001
        return Path(census_dir).parent



def _gba_buildings(census_dir: Path, aoi_gdf: gpd.GeoDataFrame, country: Optional[str] = None) -> gpd.GeoDataFrame:
    """Footprints with heights in the AOI: official cadaster first, Global Building Atlas elsewhere (`height`, `footprint_m2`, `built_m2`)."""
    from pygeofeatures import buildings

    cache = _gba_cache_root(census_dir)
    return buildings.buildings_with_heights(country, aoi_gdf, cache_dir=cache)


def _census_population_polygons(config: CityConfig, aoi_gdf: gpd.GeoDataFrame, census_dir: Path) -> tuple:
    """(polygons, population column) of the finest census level with population in at least 95% of polygons, else (None, None).

    Israel uses statistical areas plus locality remainders.
    """
    if config.country == "ISR":   # finer than localities and complete
        g = _israel_census_loader(aoi_gdf, None, "statistical_area", census_dir)
        col = next((c for c in ("cbs_population", "population") if c in g.columns), None)
        if col:
            return g, col
    resolved = _census_loader_and_levels_for_map(config.country, getattr(config, "census_module", None)) if config.uses_census else None
    if resolved is None:
        return None, None
    loader, levels = resolved
    states = list(config.census_states) if config.census_states else None
    for level in levels:
        try:
            g = loader(aoi_gdf, states, level, census_dir)
        except Exception as exc:   # noqa: BLE001 -- unpublished level: try the next
            print(f"[pipeline:{config.key}] GBA calibration: census level {level!r} not loaded ({type(exc).__name__}: {str(exc)[:120]})")
            continue
        if g is None or g.empty:
            continue
        cands = [c for c in g.columns if isinstance(c, str) and not c.startswith("worldpop") and (c in ("population", "totalPopulation") or c.endswith("_population"))]
        cands.sort(key=lambda c: (c != "population", c != "totalPopulation", len(c)))
        for col in cands:
            v = pd.to_numeric(g[col], errors="coerce")
            if v.notna().mean() >= 0.95 and v.sum() > 0:
                print(f"[pipeline:{config.key}] GBA calibration: census level {level!r} ({len(g):,} polygons, {col} {v.sum():,.0f})")
                return g.reset_index(drop=True), col
    return None, None


def _gba_cell_population(
    config: CityConfig, city_dir: Path, aoi_gdf: gpd.GeoDataFrame, census_dir: Path, cells: Iterable[str], resolution: int,
    worldpop: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Built-surface population of every native H3 cell in `cells` (aligned), before the census-total factor.

    Rate = census population / built area per census polygon; a cell takes its polygon's rate x its built area. Cells outside every polygon
    take the built-area-weighted rate of the 5 nearest polygons; without census, one WorldPop rate.
    """
    import json as _json

    from pycensus.demography.population.worldwide import gba
    from scipy.spatial import cKDTree

    cells = list(cells)
    b = _gba_buildings(census_dir, aoi_gdf, getattr(config, "country", None))
    print(f"[pipeline:{config.key}] buildings: {len(b):,} buildings, built floor area {b['built_m2'].sum() / 1e6:,.2f} km2 "
          f"({b['height_filled'].mean():.1%} heights filled)")
    bc = gba.h3_metrics(b, resolution)["builtFloorArea"]
    B = pd.Series(cells).map(bc).astype(float).fillna(0.0).to_numpy()
    polys, col = _census_population_polygons(config, aoi_gdf, census_dir)
    info = {"cells": len(cells), "built_m2_cells": float(B.sum()), "built_m2_total": float(b["built_m2"].sum())}
    if polys is None or not len(polys):   # no census: one WorldPop rate per built m2
        wp = np.nan_to_num(np.asarray(worldpop, dtype=float)) if worldpop is not None else np.zeros(len(cells))
        info["rate"] = float(wp.sum() / B.sum()) if B.sum() > 0 else None
        rate = np.full(len(cells), info["rate"] if info["rate"] is not None else np.nan)
    else:
        P = polys[[col, "geometry"]].to_crs(4326).reset_index(drop=True)
        C = pd.to_numeric(P[col], errors="coerce").fillna(0.0).to_numpy()
        pts = gpd.GeoDataFrame(geometry=b.geometry.centroid.to_crs(4326) if b.crs else b.geometry.centroid, crs=4326)
        j = gpd.sjoin(pts, P[["geometry"]], predicate="within")
        j = j[~j.index.duplicated()]
        sumB = np.bincount(j["index_right"].to_numpy(), weights=b.loc[j.index, "built_m2"].to_numpy(float), minlength=len(P))
        r = np.where(sumB > 0, C / np.where(sumB > 0, sumB, 1.0), np.nan)
        cen = gpd.GeoDataFrame(geometry=_h3_cell_centroids(cells), crs=4326)
        jc = gpd.sjoin(cen, P[["geometry"]], predicate="within")
        jc = jc[~jc.index.duplicated()]
        rate = np.full(len(cells), np.nan)
        rate[jc.index.to_numpy()] = r[jc["index_right"].to_numpy()]
        ok = np.isfinite(r)
        miss = np.isnan(rate)
        if miss.any() and ok.any():
            rp = P.geometry.representative_point()
            tree = cKDTree(np.column_stack([rp.x.to_numpy()[ok], rp.y.to_numpy()[ok]]))
            k = min(5, int(ok.sum()))
            xy = np.column_stack([np.array([g.x for g in cen.geometry[miss]]), np.array([g.y for g in cen.geometry[miss]])])
            _, nn = tree.query(xy, k=k)
            nn = nn.reshape(len(xy), k)
            rr, ww = r[ok], sumB[ok]
            rate[miss] = (rr[nn] * ww[nn]).sum(1) / np.maximum(ww[nn].sum(1), 1e-9)
        info.update(census_level_column=col, census_polygons=len(P), census_total=float(C.sum()),
                    cells_outside_census=int(miss.sum()), rate_median=float(np.nanmedian(r)) if ok.any() else None)
    est = np.nan_to_num(rate * B)
    info["estimate_cells"] = float(est.sum())
    out_dir = city_dir / "results" / "gba"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "built_surface_population.json").write_text(_json.dumps(info, indent=1, default=str))
    print(f"[pipeline:{config.key}] GBA built-surface population (before the census-total factor): " + ", ".join(f"{k} {v}" for k, v in info.items()))
    return est


def _add_gba_columns(
    config: CityConfig, census_dir: Path, aoi_gdf: gpd.GeoDataFrame, h3_by_resolution: dict | None = None,
    census_by_level: dict | None = None, h3_grid: Optional[gpd.GeoDataFrame] = None,
) -> None:
    """Add `gba_` building metrics to every H3 resolution and census level in place (computed directly; max and median do not resample)."""
    if not getattr(config, "gba_buildings", False):
        return
    from pycensus.demography.population.worldwide import gba

    b = _gba_buildings(census_dir, aoi_gdf, getattr(config, "country", None))
    cols = [f"gba_{c}" for c in gba.METRIC_COLUMNS]
    for res, grid in (h3_by_resolution or {}).items():
        m = gba.h3_metrics(b, res).add_prefix("gba_")
        for c in cols:
            grid[c] = grid["h3_cell"].map(m[c]).astype(float).fillna(0.0 if c in ("gba_buildingCount", "gba_buildingFootprintArea", "gba_builtFloorArea") else np.nan).to_numpy()
    for level, gdf in (census_by_level or {}).items():
        if "GEOID" not in gdf.columns:
            continue
        m = gba.polygon_metrics(b, gdf, "GEOID").add_prefix("gba_")
        for c in cols:
            gdf[c] = gdf["GEOID"].map(m[c]).astype(float).to_numpy()
        if h3_grid is not None and GBA_POPULATION_COLUMN in h3_grid.columns:   # sum of the finest cells inside
            pts = gpd.GeoDataFrame({"v": h3_grid[GBA_POPULATION_COLUMN].to_numpy(dtype=float)},
                                   geometry=_h3_cell_centroids(h3_grid["h3_cell"]), crs=4326).to_crs(gdf.crs)
            j = gpd.sjoin(pts, gdf[["GEOID", "geometry"]], predicate="within")
            gdf[GBA_POPULATION_COLUMN] = gdf["GEOID"].map(j.groupby("GEOID")["v"].sum()).fillna(0.0).to_numpy()
