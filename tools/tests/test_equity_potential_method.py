"""The default equity flag of studytools.stats is the development potential; the straight-line method is still available."""
import numpy as np

from studytools import stats


def city(n=4000, seed=0):
    """Synthetic density and LOS."""
    rng = np.random.default_rng(seed)
    density = np.exp(rng.uniform(np.log(50), np.log(30000), n))
    los = np.clip(5 + 80 / (1 + np.exp(-(np.log(density) - 7.5) * 1.6)) + rng.normal(0, 6, n), 1, 100)
    return density, los


def test_applying_a_fit_tile_by_tile_equals_applying_it_at_once():
    """Tiles equal the whole."""
    d, s = city()
    th = stats.equity_flag_thresholds(d, s)
    whole = stats.equity_flag_from_thresholds(d, s, None, th)
    tiles = np.concatenate([stats.equity_flag_from_thresholds(d[i:i + 1000], s[i:i + 1000], None, th) for i in range(0, len(d), 1000)])
    assert (whole == tiles).all()


def test_legacy_linear_method_is_still_there():
    """The linear method still works."""
    d, s = city()
    th = stats.equity_flag_thresholds(d, s, method="linear")
    assert {"slope", "intercept", "std_residual"} <= set(th)
    assert stats.equity_flag(d, s, method="linear").shape == d.shape


def test_too_few_cells_give_no_flags():
    """Three cells give no flags."""
    flags = stats.equity_flag(np.array([100.0, 200.0, 300.0]), np.array([10.0, 20.0, 30.0]))
    assert all(f is None for f in flags)
