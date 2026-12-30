"""`_finish_pipeline_stages` uses the chunked H3 path only with `chunked_h3_output`; `_concat_gdf_parquets` rebuilds its tiles.
"""

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
import polars as pl
import pytest
from conftest import patch_everywhere
import shapely

import studytools.pipeline as P
from studytools.params import StudyParams


class _Abort(Exception):
    """Stops `_finish_pipeline_stages` right after the dispatch."""


def _synthetic_grid(n=40):
    """Random H3 grid."""
    start = h3.latlng_to_cell(37.7749, -122.4194, 9)
    cells = list(h3.grid_disk(start, 3))[:n]
    rng = np.random.default_rng(0)
    return pl.DataFrame({
        "h3_cell": cells,
        "population": rng.uniform(0, 500, len(cells)).round(1),
        "level_of_service": rng.uniform(0, 1, len(cells)).round(3),
        "lodes_wac_workplaces": rng.uniform(0, 300, len(cells)).round(1),
    })


@pytest.mark.parametrize("chunked", [False, True])
def test_finish_pipeline_stages_dispatches_on_chunked_h3_output_flag(monkeypatch, tmp_path, chunked):
    """The flag picks the function."""
    calls = {"chunked": False, "unchunked": False}

    real_chunked = P.build_h3_by_resolution_chunked
    real_unchunked = P.build_h3_by_resolution

    def spy_chunked(*args, **kwargs):
        """Records the chunked call."""
        calls["chunked"] = True
        return real_chunked(*args, **kwargs)

    def spy_unchunked(*args, **kwargs):
        """Records the unchunked call."""
        calls["unchunked"] = True
        return real_unchunked(*args, **kwargs)

    patch_everywhere(monkeypatch, P, "build_h3_by_resolution_chunked", spy_chunked)
    patch_everywhere(monkeypatch, P, "build_h3_by_resolution", spy_unchunked)

    def abort(*a, **k):
        """Raises ``_Abort``."""
        raise _Abort()

    patch_everywhere(monkeypatch, P, "resolve_core_boundary", abort)

    df = _synthetic_grid()
    params = StudyParams(
        h3_resolution=9, stats_h3_resolution=7, map_h3_resolutions=(7, 9),
        chunked_h3_output=4 if chunked else None,
    )

    class FakeConfig:
        key = "testcity"
        uses_census = False
        display_name = "Test City"
        country = "USA"
        census_states = None
        geocode_name = None

    (tmp_path / "results" / "metro").mkdir(parents=True)

    with pytest.raises(_Abort):
        P._finish_pipeline_stages(
            city_dir=tmp_path,
            config=FakeConfig(),
            params=params,
            census_dir=tmp_path,
            aoi_gdf=None,
            h3_grid=df,
            stops=None,
            access_gdf=None,
        )

    assert calls["chunked"] is chunked
    assert calls["unchunked"] is (not chunked)


def test_concat_gdf_parquets_matches_source(tmp_path):
    """Concatenated tiles equal the source."""
    cells = list(h3.grid_disk(h3.latlng_to_cell(37.7749, -122.4194, 9), 2))
    rng = np.random.default_rng(1)
    n = len(cells)
    df = pd.DataFrame({
        "h3_cell": cells,
        "population": rng.uniform(0, 500, n).round(1),
    })
    geometry = [shapely.Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(c)]) for c in cells]
    gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")

    half = n // 2
    p1, p2 = tmp_path / "a.parquet", tmp_path / "b.parquet"
    gdf.iloc[:half].to_parquet(p1)
    gdf.iloc[half:].to_parquet(p2)

    result = P._concat_gdf_parquets([str(p1), str(p2)])
    result_sorted = result.sort_values("h3_cell").reset_index(drop=True)
    expected_sorted = gdf.sort_values("h3_cell").reset_index(drop=True)

    assert result_sorted["h3_cell"].tolist() == expected_sorted["h3_cell"].tolist()
    np.testing.assert_allclose(
        result_sorted["population"].to_numpy(), expected_sorted["population"].to_numpy()
    )
    assert result.crs == gdf.crs
