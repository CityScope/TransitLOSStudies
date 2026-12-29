"""`_join_worldpop_global_schema`: a polars left join on `h3_cell` without geometry; uncovered cells get 0; existing columns are kept.
"""

import polars as pl

from studytools import pipeline as P


def test_join_worldpop_global_schema_is_geometry_free_polars_join(monkeypatch, tmp_path):
    """Features are joined, others untouched."""
    h3_table = pl.DataFrame(
        {
            "h3_cell": ["cellA", "cellB", "cellC"],
            "population": [10.0, 20.0, 0.0],
            "level_of_service": [1.0, 2.0, 0.0],
        }
    )

    fake_features = ["malePopulation", "femalePopulation"]
    # cellC has no pixel: 0.0, not null
    fake_layer_values = {
        "malePopulation": pl.DataFrame({"h3_cell": ["cellA", "cellB"], "malePopulation": [4.0, 8.0]}),
        "femalePopulation": pl.DataFrame({"h3_cell": ["cellA", "cellB"], "femalePopulation": [6.0, 12.0]}),
    }

    monkeypatch.setattr(P, "gpd", P.gpd)  # sanity: module still has gpd for the `aoi` type hint

    import pycensus.demography.population.worldwide.worldpop.loader as loader_mod
    import pycensus.demography.population.worldwide.worldpop.h3 as worldpop_h3_mod

    monkeypatch.setattr(loader_mod, "GLOBAL_SCHEMA_FEATURES", ["population"] + fake_features, raising=False)
    monkeypatch.setattr(
        loader_mod, "download_worldpop_layer", lambda aoi, year, feature, folder, raw_folder=None: f"/fake/{feature}.tif"
    )
    monkeypatch.setattr(
        worldpop_h3_mod,
        "worldpop_raster_to_h3_fast",   # the function the join imports
        lambda tif_path, resolution, value_col: fake_layer_values[value_col],
    )

    result = P._join_worldpop_global_schema(
        h3_table, aoi=None, resolution=9, year=2025, cache_dir=tmp_path
    )

    assert isinstance(result, pl.DataFrame)
    assert "geometry" not in result.columns
    assert result.sort("h3_cell")["population"].to_list() == [10.0, 20.0, 0.0]
    assert result.sort("h3_cell")["level_of_service"].to_list() == [1.0, 2.0, 0.0]
    got = result.sort("h3_cell")
    assert got["malePopulation"].to_list() == [4.0, 8.0, 0.0]
    assert got["femalePopulation"].to_list() == [6.0, 12.0, 0.0]
    assert got["malePopulation"].null_count() == 0
    assert got["femalePopulation"].null_count() == 0


def test_join_worldpop_global_schema_skips_existing_columns(monkeypatch, tmp_path):
    """Existing columns are skipped."""
    h3_table = pl.DataFrame(
        {
            "h3_cell": ["cellA"],
            "population": [10.0],
            "malePopulation": [99.0],  # already present
        }
    )

    import pycensus.demography.population.worldwide.worldpop.loader as loader_mod
    import pycensus.demography.population.worldwide.worldpop.h3 as worldpop_h3_mod

    monkeypatch.setattr(
        loader_mod, "GLOBAL_SCHEMA_FEATURES", ["population", "malePopulation", "femalePopulation"], raising=False
    )
    calls = []

    def _fake_download(aoi, year, feature, folder, raw_folder=None):
        """Records the feature."""
        calls.append(feature)
        return f"/fake/{feature}.tif"

    monkeypatch.setattr(loader_mod, "download_worldpop_layer", _fake_download)
    monkeypatch.setattr(
        worldpop_h3_mod,
        "worldpop_raster_to_h3_fast",   # the function the join imports
        lambda tif_path, resolution, value_col: pl.DataFrame({"h3_cell": ["cellA"], value_col: [5.0]}),
    )

    result = P._join_worldpop_global_schema(h3_table, aoi=None, resolution=9, year=2025, cache_dir=tmp_path)

    # existing: not downloaded
    assert "malePopulation" not in calls
    assert result["malePopulation"].to_list() == [99.0]
    assert "femalePopulation" in calls
    assert result["femalePopulation"].to_list() == [5.0]
