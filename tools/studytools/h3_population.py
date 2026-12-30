"""Population and level of service on the H3 grid: WorldPop resampled onto cells, each with the best access of the streets near it.

A cell exists only near a street (`street_cells`, or touching one); see `population_and_access_to_h3`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterator

import geopandas as gpd
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from geohierarchy import Max, edges_to_h3_by_distance
from pycensus.demography.population.worldwide.worldpop.h3 import worldpop_raster_to_h3_fast as worldpop_raster_to_h3
from pycensus.demography.population.worldwide.worldpop.loader import _clip_to_aoi


ROADLESS_WARN_SHARE = 0.05   # warn when more than this share of a source's people / workplaces is not near a road


#: rescaling factors of this process, written to `results/rescale_factors.json`: original = mapped value / product of a column's factors
RESCALE_FACTORS: list = []


def record_rescale(step: str, source: str, what: str, total: float, kept: float, factor: float, columns: list | None = None) -> None:
    """Record the factor that rescaled a source to its official total (replaces an earlier record of the same step)."""
    key = (step, source, what)
    RESCALE_FACTORS[:] = [r for r in RESCALE_FACTORS if (r["step"], r["source"], r["what"]) != key]
    RESCALE_FACTORS.append({"step": step, "source": source, "what": what, "total": float(total), "kept_before_rescale": float(kept),
                            "factor": float(factor), "columns": list(columns) if columns is not None else None})


def log_roadless(source: str, what: str, total: float, roadless: float, moved: float, dropped: float, max_reassign_dist_m: float, rescaled_to: float | None = None,
                 how: str | None = None, columns: list | None = None, step: str = "street cells") -> None:
    """Log one source's population (or workplaces) away from roads and apply the rescaling factor; warns above `ROADLESS_WARN_SHARE`.

    Args:
        source: Source name.
        what: Quantity name.
        total: Source total.
        roadless: Amount not near a road.
        moved: Amount moved to other cells.
        dropped: Amount left out.
        max_reassign_dist_m: Reassignment reach (m).
        rescaled_to: Total to scale to by one factor, if given.
        how: Text of where the amount went.
        columns: Columns the factor applies to.
        step: Step name in the factor record.
    """
    if total <= 0:
        return
    share = roadless / total
    if rescaled_to is not None:
        kept = total - roadless
        factor = rescaled_to / kept if kept > 0 else float("nan")
        record_rescale(step, source, what, rescaled_to, kept, factor, columns)
        msg = (f"[roadless] {source} {what}: {roadless:,.0f} of {total:,.0f} ({share:.1%}) {how or 'not near a road'} -- rescaled into "
               f"the street cells, factor {factor:.4f} (applied to every cell)")
    else:
        kept = total - dropped
        factor = total / kept if kept > 0 else float("nan")
        msg = (f"[roadless] {source} {what}: {roadless:,.0f} of {total:,.0f} ({share:.1%}) not near a road -- {moved:,.0f} moved to the nearest "
               f"street cell within {max_reassign_dist_m:.0f} m, {dropped:,.0f} dropped; rescaling factor to the source total "
               f"{factor:.4f} (not applied)")
    print(("WARNING " if share > ROADLESS_WARN_SHARE else "") + msg + (f" -- over {ROADLESS_WARN_SHARE:.0%} of {source} {what} affected" if share > ROADLESS_WARN_SHARE else ""), flush=True)


def street_cells(streets_edges: gpd.GeoDataFrame | str | Path, resolution: int, max_dist_m: float, aoi_union: shapely.Geometry | None = None, chunk_size: int = 750_000) -> list:
    """Cells whose centre is within `max_dist_m` of a street edge, and inside `aoi_union` if given.

    Args:
        streets_edges: GeoDataFrame or parquet path.
        resolution: H3 resolution.
        max_dist_m: Reach (m).
        aoi_union: Area polygon (EPSG:4326).
        chunk_size: Edges per chunk.

    Returns:
        List of cell ids (error below `max_dist_m / 20`).
    """
    import h3
    import h3ronpy
    import h3ronpy.vector as h3v
    from scipy.spatial import cKDTree

    edge = h3.average_hexagon_edge_length(resolution, unit="m")
    step = max(2.0, min(edge, max_dist_m / 10.0))
    k = int(np.ceil(max_dist_m / (edge * np.sqrt(3)))) + 1
    keep: set = set()
    n_total = _num_edges(streets_edges)
    src = _spatially_sorted_path(Path(streets_edges)) if isinstance(streets_edges, (str, Path)) else streets_edges
    for chunk in _edge_chunks(src, chunk_size, n_total):
        g = chunk.geometry if chunk.crs is None or chunk.crs.to_epsg() == 4326 else chunk.geometry.to_crs(4326)
        if g.empty:
            continue
        lat0 = float(np.nanmean(g.bounds[["miny", "maxy"]].to_numpy()))
        m_per_deg = 111_320.0 * np.cos(np.radians(lat0))
        pts = shapely.get_coordinates(shapely.segmentize(g.values, step / m_per_deg))
        if not len(pts):
            continue
        base = h3v.coordinates_to_cells(pts[:, 1], pts[:, 0], resolution)
        cand = np.unique(np.asarray(h3ronpy.grid_disk(base, k, flatten=True)))
        ll = h3v.cells_to_coordinates(cand)
        lat, lng = np.asarray(ll["lat"]), np.asarray(ll["lng"])
        xy = lambda lo, la: np.column_stack([lo * m_per_deg, la * 110_574.0])  # noqa: E731
        d, _ = cKDTree(xy(pts[:, 0], pts[:, 1])).query(xy(lng, lat), distance_upper_bound=max_dist_m)
        near = cand[np.isfinite(d)]
        if aoi_union is not None and len(near):
            inside = shapely.contains_xy(aoi_union, lng[np.isfinite(d)], lat[np.isfinite(d)])
            near = near[inside]
        keep.update(near.tolist())
    ids = np.fromiter(keep, dtype=np.uint64, count=len(keep))
    out = h3ronpy.cells_to_string(ids).to_pylist() if len(ids) else []
    print(f"[h3_population] {len(out):,} res-{resolution} cells within {max_dist_m:.0f} m of a street", flush=True)
    return out


def _raster_to_cells(tif: str, resolution: int, within_aoi: set) -> pl.DataFrame:
    """A population raster resampled onto h3 (area-weighted, mass-conserving), AOI cells only."""
    df = worldpop_raster_to_h3(tif, resolution=resolution, value_col="population")
    return df.filter(pl.col("h3_cell").is_in(within_aoi)) if within_aoi is not None else df


def _scaled_onto(cells: pl.DataFrame, pop: pl.DataFrame, source: str, column: str, max_dist_m_label: str) -> pl.DataFrame:
    """`cells` with `column` = the raster population scaled by one factor that keeps the source total."""
    total = float(pop["population"].sum())
    on = cells.join(pop.rename({"population": column}), on="h3_cell", how="left").with_columns(pl.col(column).fill_null(0.0))
    inside = float(on[column].sum())
    factor = total / inside if inside > 0 else float("nan")
    log_roadless(source, "population", total, total - inside, 0.0, 0.0, 0.0, rescaled_to=total, how=f"outside the cells within {max_dist_m_label} of a street")
    if inside > 0:
        on = on.with_columns(pl.col(column) * factor)
    return on


def _street_grid_result(access_h3: pl.DataFrame, access_col: str, street_cells_df: pl.DataFrame, pop_h3: pl.DataFrame, total_before: float, masked_tif: str,
                        resolution: int, within_aoi: set, extra_rasters: dict | None) -> pl.DataFrame:
    """The `street_max_dist_m` grid: every street cell with its score and the scaled raster populations."""
    grid = street_cells_df.join(access_h3, on="h3_cell", how="left").with_columns(pl.col(access_col).fill_null(0.0))
    grid = _scaled_onto(grid, pop_h3, "WorldPop", "population", "the street distance")
    for col, tif in (extra_rasters or {}).items():
        grid = _scaled_onto(grid, _raster_to_cells(str(tif), resolution, within_aoi), col, col, "the street distance")
    print(f"[h3_population] street grid: {grid.height:,} cells, population {float(grid['population'].sum()):,.0f} (raster total {total_before:,.0f})", flush=True)
    return grid


def _num_edges(streets_edges: gpd.GeoDataFrame | str | Path) -> int:
    """Row count without materializing geometry, when given a parquet path."""
    if isinstance(streets_edges, (str, Path)):
        return pq.ParquetFile(str(streets_edges)).metadata.num_rows
    return len(streets_edges)


def _spatially_sorted_path(streets_edges_path: Path, bucket_m: float = 15_000.0) -> Path:
    """A cached copy of the edges file sorted by y band (`bucket_m` m) then x, so that row chunks are compact."""
    cache_path = streets_edges_path.with_name(streets_edges_path.stem + "_spatial_sorted.parquet")
    if cache_path.is_file() and cache_path.stat().st_mtime >= streets_edges_path.stat().st_mtime:
        return cache_path

    print(f"[h3_population] spatially sorting {streets_edges_path.name} for locality-bounded chunking", flush=True)
    pf = pq.ParquetFile(str(streets_edges_path))
    geo_meta = json.loads(pf.schema_arrow.metadata[b"geo"])
    geom_col = geo_meta["primary_column"]

    cx_parts, cy_parts = [], []
    for batch in pf.iter_batches(batch_size=200_000, columns=[geom_col]):
        geoms = shapely.from_wkb(batch.column(geom_col).to_numpy(zero_copy_only=False))
        minx, miny, maxx, maxy = shapely.bounds(geoms).T
        cx_parts.append(((minx + maxx) * 0.5).astype(np.float64))
        cy_parts.append(((miny + maxy) * 0.5).astype(np.float64))
    cx = np.concatenate(cx_parts)
    cy = np.concatenate(cy_parts)
    band = np.floor(cy / bucket_m).astype(np.int64)
    sort_idx = np.lexsort((cx, band))  # primary key `band` (last), secondary `cx`

    # geometries stay as WKB, not decoded
    table = pq.read_table(str(streets_edges_path))
    table = table.take(pa.array(sort_idx))
    tmp_path = cache_path.with_suffix(".tmp.parquet")
    pq.write_table(table, str(tmp_path))
    tmp_path.replace(cache_path)
    print(f"[h3_population]  -> cached spatially-sorted copy at {cache_path.name}", flush=True)
    return cache_path


def _edge_chunks(streets_edges: gpd.GeoDataFrame | str | Path, chunk_size: int, n_total: int) -> Iterator[gpd.GeoDataFrame]:
    """Yield the edges in chunks of at most `chunk_size` rows; a path is read row group by row group."""
    if isinstance(streets_edges, (str, Path)):
        pf = pq.ParquetFile(str(streets_edges))
        geo_meta = json.loads(pf.schema_arrow.metadata[b"geo"])
        geom_col = geo_meta["primary_column"]
        crs = geo_meta["columns"][geom_col].get("crs")
        for batch in pf.iter_batches(batch_size=chunk_size or n_total):
            df = batch.to_pandas()
            df[geom_col] = shapely.from_wkb(df[geom_col].to_numpy())
            yield gpd.GeoDataFrame(df, geometry=geom_col, crs=crs)
    else:
        step = chunk_size or n_total
        for start in range(0, n_total, step):
            yield streets_edges.iloc[start : start + step]


def _clip_and_mask(worldpop_tif: str, aoi: gpd.GeoDataFrame, aoi_wgs84: gpd.GeoDataFrame) -> str:
    """The raster cropped to the AOI bounds and masked to its polygon (cached next to the source)."""
    # the crop's name hashes the AOI bounds: cities of one country share the source raster and folder
    import hashlib

    aoi_hash = hashlib.sha1(np.asarray(aoi_wgs84.total_bounds).round(6).tobytes()).hexdigest()[:10]
    clipped_tif = str(
        Path(worldpop_tif).with_name(f"{Path(worldpop_tif).stem}_clipped_for_h3_{aoi_hash}.tif")
    )
    clipped_tif = _clip_to_aoi(worldpop_tif, aoi, clipped_tif, overwrite=False)

    # the crop is a bounding box; mask to the polygon so edge cells get no outside pixels
    masked_tif = clipped_tif.replace("_clipped_for_h3_", "_masked_for_h3_")
    if not os.path.isfile(masked_tif):
        import rasterio
        import rasterio.mask

        with rasterio.open(clipped_tif) as _src:
            _aoi_native = aoi_wgs84.to_crs(_src.crs) if _src.crs is not None else aoi_wgs84
            _masked_data, _masked_transform = rasterio.mask.mask(
                _src, _aoi_native.geometry, crop=False, nodata=0, filled=True
            )
            _profile = _src.profile.copy()
            _profile.update(nodata=0)
        with rasterio.open(masked_tif, "w", **_profile) as _dst:
            _dst.write(_masked_data)
    return masked_tif


def _raster_cells_in_aoi(masked_tif: str, resolution: int, aoi_wgs84: gpd.GeoDataFrame) -> tuple[pl.DataFrame, shapely.Geometry, set]:
    """Raster population per cell centred in the AOI, the AOI polygon and the kept cell ids."""
    pop_h3 = worldpop_raster_to_h3(masked_tif, resolution=resolution, value_col="population")

    # drop cells outside the unbuffered AOI polygon
    import h3ronpy as _h3ronpy
    import h3ronpy.vector as _h3v

    _cell_ids = _h3ronpy.cells_parse(pop_h3["h3_cell"].to_list())
    _latlng = _h3v.cells_to_coordinates(_cell_ids)
    _centroids = gpd.GeoDataFrame(
        {"h3_cell": pop_h3["h3_cell"].to_list()},
        geometry=gpd.points_from_xy(np.asarray(_latlng["lng"]), np.asarray(_latlng["lat"])),
        crs=4326,
    )
    _aoi_union = aoi_wgs84.geometry.union_all()
    _within_aoi = set(_centroids.loc[_centroids.geometry.within(_aoi_union), "h3_cell"])
    _n_before_aoi_filter = pop_h3.height
    pop_h3 = pop_h3.filter(pl.col("h3_cell").is_in(_within_aoi))
    print(
        f"[h3_population] real-AOI polygon filter (no buffer): kept {pop_h3.height:,}/"
        f"{_n_before_aoi_filter:,} cells",
        flush=True,
    )
    return pop_h3, _aoi_union, _within_aoi


def _merge_max(base: pl.DataFrame | None, part: pl.DataFrame, access_col: str) -> pl.DataFrame:
    """Max of `access_col` per cell over both tables."""
    part = pl.from_pandas(part) if not isinstance(part, pl.DataFrame) else part
    if base is None:
        return part
    if part.is_empty():
        return base
    return (
        pl.concat([base, part], how="vertical")
        .group_by("h3_cell")
        .agg(pl.col(access_col).max())
    )


def _release_memory() -> None:
    """Collect garbage and give freed memory back to the system."""
    import gc

    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass  # best effort, glibc only


def _chunked_edge_access(streets_edges: gpd.GeoDataFrame | str | Path, cells: list, access_col: str, resolution: int, margin_m: float,
                         edge_chunk_size: int, cell_batch_size: int, fallback_radius_multiplier: float | None, n_edges: int) -> pl.DataFrame:
    """Best access per cell over edge chunks; empties `cells` to free memory."""
    # each chunk only tests the cells in its own padded bounding box, else memory grows with the whole region
    import h3
    import h3ronpy
    import h3ronpy.vector as h3v

    # vectorised: a Python loop over millions of cells uses gigabytes
    cell_ids = h3ronpy.cells_parse(cells)
    _latlng = h3v.cells_to_coordinates(cell_ids)
    cell_lat = np.asarray(_latlng["lat"])
    cell_lng = np.asarray(_latlng["lng"])
    edge_len_m = h3.average_hexagon_edge_length(resolution, unit="m")
    pad_deg = (margin_m + 2 * edge_len_m) / 111_000.0 + 0.01  # generous, cheap upper bound

    # the box filter needs spatially ordered rows: sort a file once
    chunk_source = streets_edges
    if isinstance(streets_edges, (str, Path)):
        chunk_source = _spatially_sorted_path(Path(streets_edges))

    # reduce after every chunk so partial results do not pile up
    access_h3: pl.DataFrame | None = None
    processed = 0
    for chunk in _edge_chunks(chunk_source, edge_chunk_size, n_edges):
        chunk_ll = chunk if chunk.crs is None or chunk.crs.to_epsg() == 4326 else chunk.to_crs(4326)
        minx, miny, maxx, maxy = chunk_ll.total_bounds
        mask = (
            (cell_lng >= minx - pad_deg)
            & (cell_lng <= maxx + pad_deg)
            & (cell_lat >= miny - pad_deg)
            & (cell_lat <= maxy + pad_deg)
        )
        local_cells = [c for c, m in zip(cells, mask) if m]
        # sub-batched: the matching holds one array per cell and one row per match
        if not cell_batch_size or len(local_cells) <= cell_batch_size:
            cell_batches = [local_cells]
        else:
            cell_batches = [
                local_cells[i : i + cell_batch_size]
                for i in range(0, len(local_cells), cell_batch_size)
            ]
        for cell_batch in cell_batches:
            part = edges_to_h3_by_distance(
                chunk, cell_batch, access_col, resolution, margin_m, agg=Max(),
                fallback_radius_multiplier=fallback_radius_multiplier,
            )
            access_h3 = _merge_max(access_h3, part, access_col)
        processed += len(chunk)
        print(
            f"[h3_population] edges {processed}/{n_edges} "
            f"-> {access_h3.height} unique cell rows so far "
            f"({len(local_cells):,} local candidate cells in {len(cell_batches)} batch(es))",
            flush=True,
        )
    # free the cell list and coordinates before the join, the largest allocation
    cells.clear()
    del cell_lat, cell_lng
    _release_memory()
    return access_h3


def _equirect_rad(cells_list: list) -> np.ndarray:
    """Cell centres as equirectangular x, y in radians, for nearest-neighbour search over short distances."""
    import h3ronpy
    import h3ronpy.vector as h3v

    cell_ids = h3ronpy.cells_parse(list(cells_list))
    latlng = h3v.cells_to_coordinates(cell_ids)
    lat = np.asarray(latlng["lat"], dtype=float)
    lng = np.asarray(latlng["lng"], dtype=float)
    lat0 = np.deg2rad(lat.mean()) if len(lat) else 0.0
    return np.column_stack([np.deg2rad(lng) * np.cos(lat0), np.deg2rad(lat)])


def _move_roadless(kept: pl.DataFrame, dropped: pl.DataFrame, removed_total: float) -> tuple[pl.DataFrame, float]:
    """Add the people of roadless cells to the nearest street cell within 300 m; returns the cells and the people left out."""
    from scipy.spatial import cKDTree

    kept_cells = kept["h3_cell"].to_list()
    tree = cKDTree(_equirect_rad(kept_cells))
    dist, nearest = tree.query(_equirect_rad(dropped["h3_cell"].to_list()))

    # capped, or the whole unserved fringe piles onto a few border cells
    max_reassign_dist_m = 300.0
    earth_radius_m = 6_371_000.0
    max_reassign_dist_rad = max_reassign_dist_m / earth_radius_m
    within_range = dist <= max_reassign_dist_rad

    dropped_pop = dropped["population"].to_numpy().astype(float)
    excluded_total = float(dropped_pop[~within_range].sum())
    excluded_count = int((~within_range).sum())

    gained = (
        pl.DataFrame(
            {
                "h3_cell": [kept_cells[i] for i in nearest[within_range]],
                "_gained": dropped_pop[within_range],
            }
        )
        .group_by("h3_cell")
        .agg(pl.col("_gained").sum())
    )
    kept = (
        kept.join(gained, on="h3_cell", how="left")
        .with_columns((pl.col("population") + pl.col("_gained").fill_null(0.0)).alias("population"))
        .drop("_gained")
    )
    moved_total = removed_total - excluded_total
    print(
        f"[h3_population] moved {moved_total:,.0f} people from {int(within_range.sum()):,} roadless "
        f"cells onto their nearest street-touching neighbour within {max_reassign_dist_m:.0f}m "
        f"({gained.height:,} recipients); dropped {excluded_total:,.0f} people from {excluded_count:,} "
        f"roadless cells with no street-touching neighbour that close (unreachable/rural fringe)",
        flush=True,
    )
    return kept, excluded_total


def _check_conserved(result: pl.DataFrame, total_before: float, excluded_total: float) -> None:
    """Report the totals and assert that only the excluded people are gone."""
    total_after = float(result["population"].sum()) if not result.is_empty() else 0.0
    expected_after = total_before - excluded_total
    if excluded_total > 0.0:
        print(
            f"[h3_population] population conserved (minus {excluded_total:,.2f} intentionally "
            f"dropped, see above): {total_before:,.2f} -> {total_after:,.2f} across "
            f"{result.height:,} street-touching cells",
            flush=True,
        )
    else:
        print(
            f"[h3_population] population conserved: {total_before:,.2f} -> {total_after:,.2f} "
            f"across {result.height:,} street-touching cells",
            flush=True,
        )
    assert abs(expected_after - total_after) < 1e-6 * max(total_before, 1.0), (
        f"Population redistribution changed the total by more than the intentionally-dropped "
        f"remainder: expected {expected_after} ({total_before} - {excluded_total} excluded), got {total_after}"
    )


def _touching_grid(access_h3: pl.DataFrame, access_col: str, pop_h3: pl.DataFrame, total_before: float) -> pl.DataFrame:
    """The grid without `street_max_dist_m`: cells touching a street, roadless people moved to them."""
    touching = access_h3.select("h3_cell").unique()
    kept = pop_h3.join(touching, on="h3_cell", how="semi")
    dropped = pop_h3.join(touching, on="h3_cell", how="anti").filter(pl.col("population") > 0)
    removed_total = float(dropped["population"].sum())
    excluded_total = 0.0   # roadless people beyond the reassignment cap

    if removed_total > 0.0 and not kept.is_empty():
        kept, excluded_total = _move_roadless(kept, dropped, removed_total)

    log_roadless("WorldPop", "population", total_before, removed_total, removed_total - excluded_total, excluded_total, max_reassign_dist_m=300.0)
    result = kept.join(access_h3, on="h3_cell", how="left")

    _check_conserved(result, total_before, excluded_total)
    return result


def population_and_access_to_h3(
    worldpop_tif: str,
    aoi: gpd.GeoDataFrame,
    streets_edges: gpd.GeoDataFrame | str | Path,
    access_col: str = "level_of_service",
    resolution: int = 10,
    margin_m: float = 10.0,
    edge_chunk_size: int = 750_000,
    fallback_radius_multiplier: float | None = 5.0,
    cell_batch_size: int = 300_000,
    street_max_dist_m: float | None = None,
    extra_rasters: dict | None = None,
) -> pl.DataFrame:
    """Resample WorldPop onto H3 cells with the best access of the nearby street edges.

    Args:
        worldpop_tif: WorldPop population GeoTIFF (people per pixel), cropped here to `aoi`.
        aoi: Area of interest.
        streets_edges: Edges with `access_col`: a GeoDataFrame, or a parquet path read in chunks.
        access_col: Edge column given to each cell (max among the edges in reach).
        resolution: H3 resolution.
        margin_m: Metres beyond a cell diameter still counted as touching a street.
        edge_chunk_size: Edges per matching call; 0 or None for one call.
        fallback_radius_multiplier: Nearest-street fallback of `edges_to_h3_by_distance`; None disables it.
        cell_batch_size: Cells per matching call when chunked; 0 or None for one call per chunk.
        street_max_dist_m: Grid rule: every cell centred within this distance (m) of a street exists, and
            raster totals are scaled onto them by one factor. None: only WorldPop cells touching a street,
            roadless people moved to the nearest one within 300 m, or dropped.
        extra_rasters: {column: GeoTIFF} more population sources, only with `street_max_dist_m`.

    Returns:
        DataFrame with `h3_cell`, `population` and `access_col`.

    Raises:
        AssertionError: Population not conserved (without `street_max_dist_m`).
    """
    aoi_wgs84 = aoi.to_crs(4326) if aoi.crs is not None else aoi
    masked_tif = _clip_and_mask(worldpop_tif, aoi, aoi_wgs84)
    pop_h3, _aoi_union, _within_aoi = _raster_cells_in_aoi(masked_tif, resolution, aoi_wgs84)

    total_before = float(pop_h3["population"].sum())

    n_edges = _num_edges(streets_edges)
    if street_max_dist_m is not None:
        import h3 as _h3

        cells = street_cells(streets_edges, resolution, street_max_dist_m, _aoi_union, edge_chunk_size)
        street_cells_df = pl.DataFrame({"h3_cell": cells})
        # every street cell gets a score: the fallback reaches up to street_max_dist_m
        fallback_radius_multiplier = max(fallback_radius_multiplier or 0.0, street_max_dist_m / _h3.average_hexagon_edge_length(resolution, unit="m") + 1.0)
    else:
        cells = pop_h3["h3_cell"].to_list()
    if not edge_chunk_size or edge_chunk_size >= n_edges:
        whole = next(iter(_edge_chunks(streets_edges, 0, n_edges)))
        access_h3 = edges_to_h3_by_distance(
            whole, cells, access_col, resolution, margin_m, agg=Max(),
            fallback_radius_multiplier=fallback_radius_multiplier,
        )
        del cells
    else:
        access_h3 = _chunked_edge_access(streets_edges, cells, access_col, resolution, margin_m, edge_chunk_size, cell_batch_size,
                                         fallback_radius_multiplier, n_edges)
    # semi/anti joins use far less memory than id sets
    if street_max_dist_m is not None:
        return _street_grid_result(access_h3, access_col, street_cells_df, pop_h3, total_before, masked_tif, resolution, _within_aoi, extra_rasters)

    return _touching_grid(access_h3, access_col, pop_h3, total_before)
