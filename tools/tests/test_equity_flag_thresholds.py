"""`equity_flag_thresholds` + `equity_flag_from_thresholds` reproduce `equity_flag` (chunked pipeline: thresholds once, applied per tile).
"""

import numpy as np

from studytools.stats import equity_flag, equity_flag_from_thresholds, equity_flag_thresholds


def test_thresholds_decomposition_matches_equity_flag_whole_city():
    """Two steps equal one."""
    rng = np.random.default_rng(1)
    n = 500
    density = rng.exponential(scale=200, size=n)
    density[rng.choice(n, 20, replace=False)] = np.nan
    los = rng.uniform(0, 1, n)
    population = rng.uniform(1, 1000, n)

    expected = equity_flag(density, los, population)

    thresholds = equity_flag_thresholds(density, los, population)
    actual = equity_flag_from_thresholds(density, los, population, thresholds)

    assert expected.tolist() == actual.tolist()


def test_thresholds_decomposition_matches_when_split_into_tiles():
    """Global thresholds applied per slice equal the whole-city flags."""
    rng = np.random.default_rng(2)
    n = 400
    density = rng.exponential(scale=150, size=n)
    los = rng.uniform(0, 1, n)
    population = rng.uniform(1, 500, n)

    expected = equity_flag(density, los, population)
    thresholds = equity_flag_thresholds(density, los, population)

    # 5 uneven tiles
    boundaries = [0, 37, 112, 240, 355, n]
    actual = np.empty(n, dtype=object)
    for i in range(len(boundaries) - 1):
        lo, hi = boundaries[i], boundaries[i + 1]
        actual[lo:hi] = equity_flag_from_thresholds(density[lo:hi], los[lo:hi], population[lo:hi], thresholds)

    assert expected.tolist() == actual.tolist()


def test_thresholds_none_for_tiny_input():
    """Too few cells: no thresholds, no flags."""
    density = np.array([1.0, 2.0, np.nan])
    los = np.array([0.5, 0.6, 0.7])
    population = np.array([10.0, 20.0, 30.0])
    assert equity_flag_thresholds(density, los, population) is None
    flags = equity_flag_from_thresholds(density, los, population, None)
    assert flags.tolist() == [None, None, None]
