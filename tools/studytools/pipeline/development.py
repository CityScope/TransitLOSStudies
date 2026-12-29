"""Development overlay tiles from census polygons."""
from __future__ import annotations

from pathlib import Path
from typing import Optional
import geopandas as gpd
from ..config import CityConfig
from ..params import StudyParams

from .areas import (
    _load_aoi_gdf,
)
from .base import (
    MAP_CENSUS_LEVELS,
)
from .census_geometries import (
    _census_geometries_with_score,
)
from .column_names import (
    WORLDPOP_ONLY_POPULATION_CITIES,
)
from .exports import (
    _write_rescale_factors,
)
from .h3_grid import (
    build_h3_by_resolution,
)


# Census polygons are measured units: their tiles replace the H3 ones under the same level name.

DEVELOPMENT_CENSUS_LEVEL = "blockgroup"
#: False: H3 res-9 overlay; True: census polygons.
DEVELOPMENT_FROM_CENSUS = False


def development_gdf_for_map(
    census_by_level: Optional[dict[str, gpd.GeoDataFrame]]
) -> Optional[gpd.GeoDataFrame]:
    """Census polygons for the development overlay, or None to keep the H3 one."""
    if not census_by_level or not DEVELOPMENT_FROM_CENSUS:
        return None
    gdf = census_by_level.get(DEVELOPMENT_CENSUS_LEVEL)
    if gdf is None:
        # Not a USA level name: take the finest (last) level.
        values = list(census_by_level.values())
        gdf = values[-1] if values else None
    if gdf is None or gdf.empty or "equity_flag" not in gdf.columns:
        return None
    return gdf


def _development_level_name(h3_by_resolution: dict[int, gpd.GeoDataFrame]) -> str:
    """Overlay level name; must match `build_city_map`'s, it is in the tile URL."""
    resolutions = sorted(h3_by_resolution)
    candidates = [r for r in resolutions if "equity_flag" in h3_by_resolution[r].columns] or resolutions
    le9 = [r for r in candidates if r <= 9]
    return f"h3_{max(le9) if le9 else min(candidates)}"


def rebuild_development_tiles_from_census(
    development_gdf: gpd.GeoDataFrame,
    h3_by_resolution: dict[int, gpd.GeoDataFrame],
    tiles_dir: Path,
    out_dir: Path,
) -> None:
    """Replace the development overlay tiles with census polygons; call after `build_city_map`.

    Args:
        development_gdf: Polygons with `equity_flag` and `level_of_service`.
        h3_by_resolution: Cells per H3 resolution.
        tiles_dir: Map tiles folder.
        out_dir: Folder the build runs in.
    """
    import shutil

    from geohierarchy import Max
    from geohierarchy.core import GeoHierarchy
    from fancymaps.map.hierarchy import HierarchyMap

    level = _development_level_name(h3_by_resolution)
    dev_dir = Path(tiles_dir) / "development"
    shutil.rmtree(dev_dir, ignore_errors=True)
    dev_dir.mkdir(parents=True, exist_ok=True)

    gdf = development_gdf.to_crs(4326).reset_index(drop=True).copy()
    # The id is only a feature key.
    gdf["h3_cell"] = gdf["GEOID"].astype(str) if "GEOID" in gdf.columns else gdf.index.astype(str)

    hierarchy = GeoHierarchy(crs=4326)
    hierarchy.add_level(level, gdf, id_col="h3_cell", agg=Max())
    dev_map = HierarchyMap(hierarchy, levels=[level], tiles_dir=str(Path(tiles_dir) / "development"))
    from transitlos.map import build as _map_build

    dev_map.configure_level(
        level,
        style_js=_map_build._development_style_js(),
        popup_fields=["equity_flag", "level_of_service"],
    )
    dev_map.set_resolution(level, min_zoom=0, max_zoom=25)
    import contextlib

    with contextlib.chdir(out_dir):
        dev_map.build()
    print(f"[pipeline] development overlay rebuilt from {len(gdf)} census polygons -> {dev_dir}/{level}")


def rebuild_development_tiles_only(
    city_dir: Path,
    config: CityConfig,
    params: StudyParams,
    census_root: Optional[Path] = None,
) -> None:
    """Redraw only the development overlay tiles from cached results.

    Args:
        city_dir: City folder.
        config: City settings.
        params: Study parameters.
        census_root: Census cache; `<city_dir>/uscensus` when None.

    Raises:
        FileNotFoundError: No cached H3 grid.
    """
    city_dir = Path(city_dir)
    census_dir = Path(census_root) if census_root is not None else city_dir / "uscensus"
    h3_grid_path = city_dir / "results" / "metro" / "h3_grid.parquet"
    if not h3_grid_path.is_file():
        raise FileNotFoundError(f"rebuild_development_tiles_only requires cached {h3_grid_path}")

    print(f"[pipeline:{config.key}] loading cached h3 grid + AOI")
    h3_grid = gpd.read_parquet(h3_grid_path)
    aoi_gdf = _load_aoi_gdf(city_dir, config)

    h3_by_resolution = build_h3_by_resolution(
        h3_grid, params, config.uses_census, worldpop_only_population=config.key in WORLDPOP_ONLY_POPULATION_CITIES
    )
    h3_grid = h3_by_resolution[params.h3_resolution]
    _write_rescale_factors(city_dir)

    if not config.uses_census:
        print(f"[pipeline:{config.key}] not a census city -- h3 development overlay is correct, nothing to do")
        return

    census_by_level = _census_geometries_with_score(
        h3_grid, aoi_gdf, config.census_states, MAP_CENSUS_LEVELS, census_dir,
        country=config.country, census_module=config.census_module,
        chunk_h3_resolution=params.isochrone_chunk_h3_resolution,
        worldpop_only_population=config.key in WORLDPOP_ONLY_POPULATION_CITIES,
    )
    development_gdf = development_gdf_for_map(census_by_level)
    if development_gdf is None:
        print(f"[pipeline:{config.key}] no census development geometry available -- leaving h3 overlay in place")
        return

    rebuild_development_tiles_from_census(development_gdf, h3_by_resolution, city_dir / "map_tiles", city_dir)
    print(f"[pipeline:{config.key}] done -- map.html and all other tile layers untouched")
