"""The `.share` / `.density` variants of population, workplaces and population+workplaces in the city summary.
"""

import geopandas as gpd
import numpy as np
from shapely.geometry import Polygon

from studytools.pipeline import (
    RELATIVE_STATS_BASE_COLUMNS,
    _relative_column_stats_for_grid,
    write_city_summary,
)


def _square(x0, y0, side=0.01):
    """Square polygon."""
    return Polygon([(x0, y0), (x0 + side, y0), (x0 + side, y0 + side), (x0, y0 + side)])


def _make_grid(n=4, with_workplaces=True):
    """``n`` squares of 1 km2 in a metric CRS."""
    geoms = [Polygon([(i * 2000, 0), (i * 2000 + 1000, 0), (i * 2000 + 1000, 1000), (i * 2000, 1000)]) for i in range(n)]
    data = {
        "population": [100.0, 200.0, 300.0, 400.0][:n],
        "area_m2": [1_000_000.0] * n,
        "geometry": geoms,
    }
    if with_workplaces:
        data["lodes_wac_workplaces"] = [10.0, 20.0, 30.0, 40.0][:n]
        data["pop_workplaces_total"] = [110.0, 220.0, 330.0, 440.0][:n]
    gdf = gpd.GeoDataFrame(data, crs="EPSG:32619")
    return gdf


def test_relative_stats_base_columns_are_population_jobs_and_combined():
    """The three base columns."""
    keys = [k for k, _label in RELATIVE_STATS_BASE_COLUMNS]
    assert keys == ["population", "lodes_wac_workplaces", "pop_workplaces_total"]


def test_density_is_value_over_cell_area_km2():
    """Density is value per km2."""
    grid = _make_grid(with_workplaces=False)
    population = grid["population"].to_numpy(dtype=float)
    out = _relative_column_stats_for_grid(grid, population)
    # 1 km2 cells: density = value; population-weighted mean = sum(w*w)/sum(w)
    expected = (100**2 + 200**2 + 300**2 + 400**2) / (100 + 200 + 300 + 400)
    assert out["population.density"] == pytest_approx(expected)


def test_share_is_value_over_grid_total():
    """Share is value over the total."""
    grid = _make_grid(with_workplaces=False)
    population = grid["population"].to_numpy(dtype=float)
    out = _relative_column_stats_for_grid(grid, population)
    total = 100.0 + 200.0 + 300.0 + 400.0
    shares = np.array([100, 200, 300, 400]) / total
    expected = float(np.average(shares, weights=population))
    assert out["population.share"] == pytest_approx(expected)


def test_missing_workplaces_column_gracefully_omitted():
    """Without workplaces only population columns."""
    grid = _make_grid(with_workplaces=False)
    population = grid["population"].to_numpy(dtype=float)
    out = _relative_column_stats_for_grid(grid, population)
    assert "lodes_wac_workplaces.share" not in out
    assert "lodes_wac_workplaces.density" not in out
    assert "pop_workplaces_total.share" not in out
    # population is present, so its keys must exist.
    assert "population.share" in out
    assert "population.density" in out


def test_all_three_base_columns_present_when_jobs_data_exists():
    """With workplaces all columns."""
    grid = _make_grid(with_workplaces=True)
    population = grid["population"].to_numpy(dtype=float)
    out = _relative_column_stats_for_grid(grid, population)
    for col, _label in RELATIVE_STATS_BASE_COLUMNS:
        assert f"{col}.share" in out, f"missing {col}.share"
        assert f"{col}.density" in out, f"missing {col}.density"


def test_write_city_summary_merges_relative_columns_into_column_stats(tmp_path):
    """The summary holds both kinds."""
    grid = _make_grid(with_workplaces=True)
    population = grid["population"].to_numpy(dtype=float)
    access = np.array([0.5, 0.6, 0.7, 0.8])
    summary = write_city_summary(
        tmp_path,
        "Test City",
        metro_access=access,
        metro_population=population,
        core_access=access[:2],
        core_population=population[:2],
        metro_grid=grid,
        core_grid=grid.iloc[:2],
    )
    metro_stats = summary["column_stats"]["metro"]
    # absolute columns
    assert "population" in metro_stats
    assert "pop_workplaces_total" in metro_stats
    # relative columns
    assert "population.share" in metro_stats
    assert "population.density" in metro_stats
    assert "lodes_wac_workplaces.share" in metro_stats
    assert "pop_workplaces_total.density" in metro_stats

    out_path = tmp_path / "results" / "summary.json"
    assert out_path.exists()


def pytest_approx(x):
    """``pytest.approx``."""
    import pytest

    return pytest.approx(x, rel=1e-6)
