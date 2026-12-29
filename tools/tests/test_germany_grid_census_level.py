"""Germany's `grid` census level: the Zensus 100 m squares as native polygons, not H3. Offline.
"""

from __future__ import annotations

import geopandas as gpd
import pytest
from conftest import patch_everywhere
from shapely.geometry import box

from studytools import pipeline as P


@pytest.fixture
def fake_zensus_grid(monkeypatch):
    """A small real-shaped synthetic 100m grid near Hamburg (3 cells, pop 42+8+15=65)."""

    def fake_load(aoi=None, data_dir=None):
        """Three synthetic cells."""
        cx, cy = 9.9906, 53.5492
        cells = gpd.GeoDataFrame(
            {"GEOID": ["A", "B", "C"], "population": [42, 8, 15]},
            geometry=[
                box(cx - 0.0005, cy - 0.0005, cx, cy),
                box(cx, cy, cx + 0.0005, cy + 0.0005),
                box(cx + 0.0005, cy, cx + 0.001, cy + 0.0005),
            ],
            crs=4326,
        )
        return cells

    monkeypatch.setattr("pycensus.clients.destatis.zensus_grid.loader.load", fake_load)
    return fake_load


class TestGermanyGridCensusLoader:
    def test_grid_is_finest_level_in_germany_levels(self):
        """"grid" is first and not an admin level."""
        assert P.GERMANY_LEVELS[0] == "grid"
        assert "grid" not in P.GERMANY_ADMIN_LEVELS

    def test_join_census_h3_join_excludes_grid_level(self, monkeypatch, tmp_path):
        # "grid" is joined by `_join_zensus_grid_population`, not as an admin polygon
        """The H3 join skips "grid"."""
        seen_levels = {}

        def fake_join_polygon_stats(h3_grid, aoi, states, levels, cache_dir, loader, keep_columns, prefix):
            # keep the census join, not the elections
            """Records the levels."""
            if prefix == "destatis_":
                seen_levels["levels"] = levels
            return h3_grid

        def fake_join_zensus(h3_grid, aoi, cache_dir):
            """Returns the grid."""
            return h3_grid

        patch_everywhere(monkeypatch, P, "_join_polygon_stats", fake_join_polygon_stats)
        patch_everywhere(monkeypatch, P, "_join_zensus_grid_population", fake_join_zensus)

        P._join_census(
            h3_grid="fake_h3_grid", aoi="fake_aoi", states=None, census_levels=("district",),
            cache_dir=tmp_path, country="DEU", census_module=None,
        )
        assert "grid" not in seen_levels["levels"]
        assert seen_levels["levels"] == P.GERMANY_ADMIN_LEVELS

    def test_census_loader_and_levels_for_map_includes_grid(self):
        """The map levels include "grid"."""
        loader, levels = P._census_loader_and_levels_for_map("DEU", None)
        assert loader is P._germany_map_census_loader
        assert levels == P.GERMANY_LEVELS
        assert "grid" in levels

    def test_grid_loader_returns_native_rectangles_not_h3(self, fake_zensus_grid, tmp_path):
        """Source squares pass unchanged."""
        aoi = gpd.GeoDataFrame(geometry=[box(9.9, 53.5, 10.1, 53.6)], crs=4326)
        out = P._germany_grid_census_loader(aoi=aoi, states=None, level="grid", cache_dir=tmp_path)

        assert not out.empty
        # one row per source cell, no H3 columns
        assert "h3_cell" not in out.columns
        assert "resolution" not in out.columns
        assert list(out["GEOID"]) == ["A", "B", "C"]
        assert out["population"].sum() == pytest.approx(65.0)
        assert len(out) == 3
        assert all(geom.geom_type == "Polygon" for geom in out.geometry)

    def test_map_dispatch_routes_grid_level_to_grid_loader(self, fake_zensus_grid, tmp_path):
        """"grid" goes to the grid loader."""
        aoi = gpd.GeoDataFrame(geometry=[box(9.9, 53.5, 10.1, 53.6)], crs=4326)
        out = P._germany_map_census_loader(aoi=aoi, states=None, level="grid", cache_dir=tmp_path)
        assert "h3_cell" not in out.columns
        assert out["population"].sum() == pytest.approx(65.0)

    def test_map_dispatch_routes_admin_level_to_destatis_loader(self, monkeypatch, tmp_path):
        """Admin levels go to Destatis."""
        calls = {}

        def fake_destatis_load(aoi=None, level=None, cache_dir=None, **kwargs):
            """Records the level."""
            calls["level"] = level
            return gpd.GeoDataFrame({"population": [1.0]}, geometry=[box(0, 0, 1, 1)], crs=4326)

        monkeypatch.setattr(
            "pycensus.clients.destatis.destatis.loader.load", fake_destatis_load
        )
        aoi = gpd.GeoDataFrame(geometry=[box(9.9, 53.5, 10.1, 53.6)], crs=4326)
        out = P._germany_map_census_loader(aoi=aoi, states=None, level="kreis", cache_dir=tmp_path)
        assert calls["level"] == "kreis"
        assert not out.empty

    def test_grid_loader_empty_for_aoi_outside_germany(self, monkeypatch, tmp_path):
        """Outside Germany: empty."""
        def fake_load_empty(aoi=None, data_dir=None):
            """No cells."""
            return gpd.GeoDataFrame({"GEOID": [], "population": []}, geometry=[], crs=4326)

        monkeypatch.setattr("pycensus.clients.destatis.zensus_grid.loader.load", fake_load_empty)
        aoi = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs=4326)
        out = P._germany_grid_census_loader(aoi=aoi, states=None, level="grid", cache_dir=tmp_path)
        assert out.empty
