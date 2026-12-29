"""`_residual_backfill`: a coarser census level fills empty cells without giving them the finer level's unplaced mass (lakes).
"""
import numpy as np

from studytools.pipeline import _residual_backfill


def test_unplaced_finer_mass_does_not_go_to_empty_water_cells():
    """Water cells get only their weight share."""
    cur = np.array([450.0, 450.0, np.nan, np.nan])   # 100 of 1000 not placed
    out = _residual_backfill(cur, np.isnan(cur), np.arange(4), np.zeros(4, int), np.array([1000.0]), np.array([500.0, 500.0, 1.0, 1.0]))
    assert np.isnan(out[:2]).all()
    assert out[2:].sum() < 5.0                        # own weight share only


def test_column_with_no_finer_level_is_split_by_weight():
    """Split by weight."""
    cur = np.full(4, np.nan)
    out = _residual_backfill(cur, np.isnan(cur), np.arange(4), np.zeros(4, int), np.array([1000.0]), np.array([400.0, 400.0, 100.0, 100.0]))
    assert np.allclose(out, [400.0, 400.0, 100.0, 100.0])


def test_never_more_than_the_residual():
    """The fill is at most the residual."""
    cur = np.array([900.0, np.nan])                   # 900 of 1000 already placed
    out = _residual_backfill(cur, np.isnan(cur), np.arange(2), np.zeros(2, int), np.array([1000.0]), np.array([1.0, 1.0]))
    assert np.isclose(out[1], 100.0)
