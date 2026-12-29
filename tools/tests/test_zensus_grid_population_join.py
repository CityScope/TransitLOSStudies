"""`_join_zensus_grid_population`: WorldPop replaced by the Zensus 100 m grid, area-weighted; squares outside the H3 cells add nothing. Offline.
"""

from __future__ import annotations

import geopandas as gpd
import h3
import polars as pl
import pytest
from conftest import patch_everywhere
from shapely.geometry import box
from UrbanAccessAnalyzer import h3_ops

from studytools import pipeline as P


def _hamburg_h3_grid(resolution=9):
    """Seven H3 cells in Hamburg."""
    center = h3.latlng_to_cell(53.55, 9.99, resolution)
    cells = list(h3.grid_disk(center, 1))
    df = pl.DataFrame(
        {
            "h3_cell": cells,
            "population": [100.0] * len(cells),  # WorldPop-derived placeholder
            "level_of_service": [1.0] * len(cells),
        }
    )
    grid = h3_ops.to_gdf(df, h3_column="h3_cell")
    grid["area_m2"] = 1_000_000.0
    grid["pop_density"] = grid["population"]
    return grid


@pytest.fixture
def fake_zensus_grid(monkeypatch):
    """Monkeypatch the real Zensus grid loader with real-shaped synthetic 100m cells."""

    def fake_load(aoi=None, data_dir=None):
        # two squares inside the grid and one far outside
        """Synthetic squares."""
        cx, cy = 9.9906, 53.5492
        cells = gpd.GeoDataFrame(
            {
                "GEOID": ["A", "B", "FAR"],
                "population": [42, 8, 15],
            },
            geometry=[
                box(cx - 0.0005, cy - 0.0005, cx, cy),
                box(cx, cy, cx + 0.0005, cy + 0.0005),
                box(20.0, 53.5, 20.0005, 53.5005),  # far outside the AOI's H3 cells
            ],
            crs=4326,
        )
        return cells

    monkeypatch.setattr("pycensus.clients.destatis.zensus_grid.loader.load", fake_load)
    return fake_load


class TestJoinZensusGridPopulation:
    def test_replaces_population_and_keeps_worldpop(self, fake_zensus_grid, tmp_path):
        """Population replaced, WorldPop kept."""
        h3_grid = _hamburg_h3_grid()
        aoi = gpd.GeoDataFrame(geometry=[box(9.9, 53.5, 10.1, 53.6)], crs=4326)

        result = P._join_zensus_grid_population(h3_grid, aoi, tmp_path)

        assert "population_worldpop" in result.columns
        assert (result["population_worldpop"] == 100.0).all()  # untouched original WorldPop values

        # "FAR" overlaps no cell: 42 + 8
        assert result["population"].sum() == pytest.approx(50.0)

        expected_density = result["population"] / (result["area_m2"] / 1e6)
        assert result["pop_density"].to_numpy() == pytest.approx(expected_density.to_numpy())

    def test_empty_zensus_grid_keeps_worldpop_population(self, monkeypatch, tmp_path):
        """Empty grid changes nothing."""
        def fake_load_empty(aoi=None, data_dir=None):
            """No cells."""
            return gpd.GeoDataFrame({"GEOID": [], "population": []}, geometry=[], crs=4326)

        monkeypatch.setattr("pycensus.clients.destatis.zensus_grid.loader.load", fake_load_empty)

        h3_grid = _hamburg_h3_grid()
        aoi = gpd.GeoDataFrame(geometry=[box(9.9, 53.5, 10.1, 53.6)], crs=4326)
        result = P._join_zensus_grid_population(h3_grid, aoi, tmp_path)

        assert "population_worldpop" not in result.columns
        assert (result["population"] == 100.0).all()

    def test_wired_into_germany_census_dispatch(self, monkeypatch, tmp_path, capsys):
        # DEU calls the grid join and swallows its failure
        """DEU dispatch calls it."""
        calls = {}

        def fake_join_polygon_stats(h3_grid, aoi, states, levels, cache_dir, loader, keep_columns, prefix):
            """Records the call."""
            calls["polygon_stats_called"] = True
            return h3_grid

        def fake_join_zensus(h3_grid, aoi, cache_dir):
            """Records the call and fails."""
            calls["zensus_called"] = True
            raise RuntimeError("simulated Destatis outage")

        patch_everywhere(monkeypatch, P, "_join_polygon_stats", fake_join_polygon_stats)
        patch_everywhere(monkeypatch, P, "_join_zensus_grid_population", fake_join_zensus)

        result = P._join_census(
            h3_grid="fake_h3_grid",
            aoi="fake_aoi",
            states=None,
            census_levels=("district",),
            cache_dir=tmp_path,
            country="DEU",
            census_module=None,
        )

        assert calls == {"polygon_stats_called": True, "zensus_called": True}
        assert result == "fake_h3_grid"  # failure swallowed, h3_grid returned unchanged
        assert "skipping Zensus grid population replacement" in capsys.readouterr().out
