"""The equity flag of the map and its helpers (numpy, no I/O)."""

from __future__ import annotations

from typing import Optional

import numpy as np


def discretize_score(scores: np.ndarray, bin_width: float = 5.0) -> np.ndarray:
    """Round scores to multiples of `bin_width` within [0, 100].

    Args:
        scores: `level_of_service` values (0-100); NaN stays.
        bin_width: Bin width in score points.

    Returns:
        Array of the same shape.
    """
    snapped = np.round(scores / bin_width) * bin_width
    snapped = np.round(snapped, 10)
    return np.clip(snapped, 0.0, 100.0)


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    """Population-weighted mean, ignoring non-finite/negative-weight rows."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights >= 0)
    if not mask.any() or np.sum(weights[mask]) <= 0:
        return float("nan")
    return float(np.sum(values[mask] * weights[mask]) / np.sum(weights[mask]))


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Population-weighted median: the value at which cumulative weight first reaches 50%."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights >= 0)
    values, weights = values[mask], weights[mask]
    if values.size == 0 or np.sum(weights) <= 0:
        return float("nan")
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cum = np.cumsum(weights)
    cutoff = 0.5 * cum[-1]
    idx = int(np.searchsorted(cum, cutoff))
    idx = min(idx, values.size - 1)
    return float(values[idx])


def equity_flag(
    pop_density: np.ndarray,
    level_of_service: np.ndarray,
    population: Optional[np.ndarray] = None,
    method: str = "potential",
) -> np.ndarray:
    """Flag cells "more_housing" or "more_transit" from density and level of service.

    Args:
        pop_density: Density per cell (/km2).
        level_of_service: Score per cell (0-100).
        population: Not used.
        method: "potential" (`transitlos.stats.potential`: more than one std below the typical service or
            density) or "linear" (residual beyond one std of the fit `LOS ~ log(density)`).
        cells: H3 ids, to leave out unbuildable land.

    Returns:
        Object array of "more_housing", "more_transit" or None.
    """
    thresholds = equity_flag_thresholds(pop_density, level_of_service, population, method=method)
    return equity_flag_from_thresholds(pop_density, level_of_service, population, thresholds)


def equity_flag_thresholds(
    pop_density: np.ndarray, level_of_service: np.ndarray, population: Optional[np.ndarray] = None, method: str = "potential", cells: np.ndarray | list | None = None
) -> Optional[dict]:
    """The thresholds of `equity_flag`, fitted once so that tiles can be flagged one at a time.

    Args:
        pop_density: Density per cell (/km2).
        level_of_service: Score per cell (0-100).
        population: Not used.
        method: As in `equity_flag`.
        cells: As in `equity_flag`.

    Returns:
        Thresholds, or None with fewer than 4 finite positive-density rows or zero residual spread.
    """
    if method == "potential":
        from transitlos.stats import potential

        return potential.fit_potential(pop_density, level_of_service, unbuildable=None if cells is None else unbuildable_for_cells(cells))
    density = np.asarray(pop_density, dtype=float)
    los = np.asarray(level_of_service, dtype=float)
    # fit on cells with service only (no access would skew the line); applied to all cells
    finite = np.isfinite(density) & np.isfinite(los) & (density > 0) & (los > 0)
    if finite.sum() < 4:
        return None

    x = np.log(density[finite])
    y = los[finite]
    slope, intercept = np.polyfit(x, y, 1)
    residuals = y - (slope * x + intercept)
    std_residual = float(np.std(residuals))
    if not np.isfinite(std_residual) or std_residual == 0:
        return None

    return {"slope": float(slope), "intercept": float(intercept), "std_residual": std_residual}


_UB_CACHE: dict = {}


def unbuildable_for_cells(cells: np.ndarray | list) -> Optional[np.ndarray]:
    """Unbuildable share (0-1: parks, water, protected, forest) per cell from the file of ``PTLOS_LANDUSE_CELLS``; None if unset."""
    import os

    path = os.environ.get("PTLOS_LANDUSE_CELLS")
    if not path or not os.path.isfile(path):
        return None
    import h3
    import pandas as pd

    if path not in _UB_CACHE:
        d = pd.read_parquet(path)
        m = dict(zip(d["h3_cell"], d["unbuildable_share"].astype(float)))
        _UB_CACHE[path] = (m, h3.get_resolution(next(iter(m))) if m else 0)
    m, r0 = _UB_CACHE[path]
    out = np.zeros(len(cells))
    for i, c in enumerate(cells):
        c = c if isinstance(c, str) else format(int(c), "x")
        r = h3.get_resolution(c)
        if r == r0:
            out[i] = m.get(c, 0.0)
        elif r > r0:
            out[i] = m.get(h3.cell_to_parent(c, r0), 0.0)
        else:
            ch = h3.cell_to_children(c, r0)
            out[i] = np.mean([m.get(x, 0.0) for x in ch])
    return out


def equity_flag_from_thresholds(
    pop_density: np.ndarray,
    level_of_service: np.ndarray,
    population: Optional[np.ndarray],
    thresholds: Optional[dict],
    cells: np.ndarray | list | None = None,
) -> np.ndarray:
    """Flag rows with the thresholds of `equity_flag_thresholds`.

    Args:
        pop_density: Density per cell (/km2).
        level_of_service: Score per cell (0-100).
        population: Not used.
        thresholds: Fitted thresholds; None flags nothing.
        cells: As in `equity_flag`.

    Returns:
        Object array of "more_housing", "more_transit" or None.
    """
    density = np.asarray(pop_density, dtype=float)
    los = np.asarray(level_of_service, dtype=float)
    flags = np.full(density.shape, None, dtype=object)
    if thresholds is None:
        return flags
    if thresholds.get("method") == "potential":
        from transitlos.stats import potential

        return potential.potential_flags(density, los, thresholds, unbuildable=None if cells is None else unbuildable_for_cells(cells))

    finite = np.isfinite(density) & np.isfinite(los) & (density > 0)
    if not finite.any():
        return flags

    predicted = np.full(density.shape, np.nan)
    predicted[finite] = thresholds["slope"] * np.log(density[finite]) + thresholds["intercept"]
    residual = los - predicted
    std = thresholds["std_residual"]

    flags[finite & (residual > std)] = "more_housing"
    # "more_transit" also needs over 1000 /km2; "more_housing" has no density condition
    flags[finite & (residual < -std) & (density > 1000)] = "more_transit"
    return flags
