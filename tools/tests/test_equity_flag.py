"""`equity_flag` on a synthetic dataset with hand-computed results.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

# loaded by file path
_STATS_PATH = Path(__file__).resolve().parents[1] / "studytools" / "stats.py"
_spec = importlib.util.spec_from_file_location("cs_transitlos_stats", _STATS_PATH)
_stats = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _stats  # dataclass field resolution needs this in sys.modules first
_spec.loader.exec_module(_stats)
equity_flag = _stats.equity_flag


def _synthetic_dataset():
    # 8 cells, equal population weight. Density is 1..8 (already sorted).
    # Level of service is chosen so the low-density/high-access cell (density=1,
    # access=0.9) should be flagged "more_housing", and the high-density/
    # low-access cell (density=8, access=0.1) should be flagged "more_transit".
    """Eight cells of equal population."""
    density = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=float)
    access = np.array([0.9, 0.8, 0.3, 0.2, 0.7, 0.6, 0.4, 0.1], dtype=float)
    population = np.ones(8)
    return density, access, population


def test_equity_flag_labels_match_regression_residuals():
    """Linear method: flags cells more than one residual std from the fit of LOS on log density (checked with `polyfit`)."""
    density, access, population = _synthetic_dataset()
    density = density * 1000.0  # # residents / km2: "more_transit" also needs a density above 1000
    x = np.log(density)
    slope, intercept = np.polyfit(x, access, 1)
    residuals = access - (slope * x + intercept)
    std = residuals.std()
    expected = np.full(8, None, dtype=object)
    expected[residuals > std] = "more_housing"
    expected[(residuals < -std) & (density > 1000)] = "more_transit"

    flags = equity_flag(density, access, population, method="linear")   # the default is the development potential
    np.testing.assert_array_equal(flags, expected)
