"""`edges_to_h3_by_distance` over batches of cells, merged by max as in `h3_population`, equals one call.
"""

import geopandas as gpd
import polars as pl
import pytest
from shapely.geometry import LineString, box

from geohierarchy import Max, edges_to_h3_by_distance
from geohierarchy.utils import h3_cells


@pytest.fixture
def scattered_edges():
    # some cells match within `margin_m`, others only by the fallback
    """Four short streets."""
    return gpd.GeoDataFrame(
        {
            "level_of_service": [10.0, 20.0, 30.0, 40.0],
            "geometry": [
                LineString([(0.001, 0.001), (0.003, 0.003)]),
                LineString([(0.020, 0.005), (0.022, 0.007)]),
                LineString([(0.040, 0.040), (0.042, 0.042)]),
                LineString([(0.005, 0.045), (0.007, 0.047)]),
            ],
        },
        crs="EPSG:4326",
    )


@pytest.fixture
def candidate_cells(scattered_edges):
    """Res-9 cells of the box."""
    bbox_gdf = gpd.GeoDataFrame({"geometry": [box(0, 0, 0.05, 0.05)]}, crs="EPSG:4326")
    grid = h3_cells(bbox_gdf, resolution=9)
    return grid["h3"].tolist()


def _merge(base: pl.DataFrame | None, part: pl.DataFrame) -> pl.DataFrame:
    """Max per cell of two results."""
    if base is None:
        return part
    if part.is_empty():
        return base
    return (
        pl.concat([base, part], how="vertical")
        .group_by("h3_cell")
        .agg(pl.col("level_of_service").max())
    )


def test_cell_batching_matches_unbatched(scattered_edges, candidate_cells):
    """Batched equals unbatched."""
    assert len(candidate_cells) > 8, "fixture should produce enough cells to make batching meaningful"

    unbatched = edges_to_h3_by_distance(
        scattered_edges,
        candidate_cells,
        columns="level_of_service",
        resolution=9,
        margin_m=10.0,
        agg=Max(),
        fallback_radius_multiplier=5.0,
    )

    batch_size = max(1, len(candidate_cells) // 4)  # force >= 4 batches
    batched = None
    for i in range(0, len(candidate_cells), batch_size):
        part = edges_to_h3_by_distance(
            scattered_edges,
            candidate_cells[i : i + batch_size],
            columns="level_of_service",
            resolution=9,
            margin_m=10.0,
            agg=Max(),
            fallback_radius_multiplier=5.0,
        )
        batched = _merge(batched, part)

    assert set(unbatched["h3_cell"].to_list()) == set(batched["h3_cell"].to_list())

    unbatched_sorted = unbatched.sort("h3_cell")
    batched_sorted = batched.sort("h3_cell")
    assert unbatched_sorted["h3_cell"].to_list() == batched_sorted["h3_cell"].to_list()
    assert unbatched_sorted["level_of_service"].to_list() == pytest.approx(
        batched_sorted["level_of_service"].to_list()
    )


def test_cell_batching_disabled_is_single_batch(scattered_edges, candidate_cells):
    # a batch at least as large as the list is one plain call
    """One batch equals the plain call."""
    unbatched = edges_to_h3_by_distance(
        scattered_edges,
        candidate_cells,
        columns="level_of_service",
        resolution=9,
        margin_m=10.0,
        agg=Max(),
        fallback_radius_multiplier=5.0,
    )
    single_batch = edges_to_h3_by_distance(
        scattered_edges,
        candidate_cells[: len(candidate_cells)],
        columns="level_of_service",
        resolution=9,
        margin_m=10.0,
        agg=Max(),
        fallback_radius_multiplier=5.0,
    )
    assert unbatched.sort("h3_cell").equals(single_batch.sort("h3_cell"))
