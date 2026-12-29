"""``studytools.stats.unbuildable_for_cells``: the land-use share of H3 cells of any resolution."""
import h3
import pandas as pd

from studytools import stats


def test_cells_take_their_own_parent_or_mean_of_children(tmp_path, monkeypatch):
    """Own value, mean of children or parent value."""
    cell = h3.latlng_to_cell(41.0, 2.0, 9)
    kids = sorted(h3.cell_to_children(cell, 10))
    f = tmp_path / "l.parquet"
    pd.DataFrame({"h3_cell": kids, "unbuildable_share": [1.0] + [0.0] * (len(kids) - 1)}).to_parquet(f)
    monkeypatch.setenv("PTLOS_LANDUSE_CELLS", str(f))
    stats._UB_CACHE.clear()
    out = stats.unbuildable_for_cells([kids[0], kids[1], cell, h3.cell_to_children(kids[0], 11)[0]])
    assert out[0] == 1.0 and out[1] == 0.0                     # the file's own resolution
    assert abs(out[2] - 1 / len(kids)) < 1e-9                  # a coarser cell: the mean of its children
    assert out[3] == 1.0                                       # a finer cell: its parent's share
    monkeypatch.delenv("PTLOS_LANDUSE_CELLS")
    assert stats.unbuildable_for_cells([cell]) is None
