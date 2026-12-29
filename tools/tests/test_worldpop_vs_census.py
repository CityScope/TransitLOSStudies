"""WorldPop's over- and underestimation always come from the finest grid, whatever the map tables hold."""
import h3
import numpy as np
import pandas as pd
import pytest
from studytools.pipeline.worldpop import _compare_worldpop_with_census


@pytest.fixture
def city(tmp_path):
    """City folder, stored table and true WorldPop."""
    parents = sorted(h3.grid_disk(h3.latlng_to_cell(-36.8, -73.05, 8), 1))
    cells = [c for p in parents for c in h3.cell_to_children(p, 9)]
    census = np.arange(len(cells), dtype=float)
    worldpop = census[::-1] * 2.0
    d = tmp_path / "city"
    (d / "results" / "metro").mkdir(parents=True)
    pd.DataFrame({"h3_cell": cells, "census_residents": census, "worldpop_residents": worldpop}).to_parquet(d / "results" / "metro" / "h3_grid.parquet")
    coarse = pd.Series(census).groupby([h3.cell_to_parent(c, 8) for c in cells]).sum()
    # stored table: census under WorldPop's name, no census column
    table = pd.DataFrame({"h3_cell": coarse.index, "population": coarse.to_numpy(), "worldpop_residents": coarse.to_numpy(), "worldpop_overestimation_share": 1.0,
                          "worldpop_underestimation_share": 0.0, "worldpop_population_density": 0.0, "worldpop_population_per_km2_buffer_1km": 0.0})
    return d, table, pd.Series(worldpop / 2.0).groupby([h3.cell_to_parent(c, 8) for c in cells]).sum()


def test_a_copy_of_the_census_is_replaced(city):
    """WorldPop comes from the finest grid."""
    d, table, worldpop = city
    frames = {8: table}
    stats = _compare_worldpop_with_census(d, frames, {}, table.copy())
    for t in (frames[8], stats):
        w, c = t["worldpop_residents"].to_numpy(), t["population"].to_numpy()
        np.testing.assert_allclose(w, worldpop.loc[t["h3_cell"]].to_numpy())
        np.testing.assert_allclose(w.sum(), c.sum())
        np.testing.assert_allclose(t["census_residents"], c)
        np.testing.assert_allclose(t["worldpop_overestimation_share"], np.maximum(w - c, 0) / w)
        np.testing.assert_allclose(t["worldpop_underestimation_share"], np.maximum(c - w, 0) / c)
        np.testing.assert_allclose(t["worldpop_population_density"], w / [h3.cell_area(x, unit="km^2") for x in t["h3_cell"]])
        assert (t["worldpop_population_per_km2_buffer_1km"] > 0).all()


def test_without_a_census_nothing_changes(tmp_path, city):
    """No census: unchanged."""
    _, table, _ = city
    out = _compare_worldpop_with_census(tmp_path, {8: table}, {}, table)
    pd.testing.assert_frame_equal(out, table)
