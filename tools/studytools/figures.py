"""Matplotlib JPG figures: % of cells per category."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def percent_area_bar(shares: dict[str, float], title: str, out_path: str) -> str:
    """Bar chart of the share of h3 cells falling into each category.

    Args:
        shares: Mapping of category label (e.g. `"more_transit"`,
            `"more_housing"`) to its fraction of h3 cells (0-1).
        title: Plot title.
        out_path: Destination `.jpg` path (parent directory created).

    Returns:
        `out_path`.
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.5, 4.5), dpi=150)
    labels = list(shares.keys())
    values = [shares[k] * 100 for k in labels]
    ax.bar(labels, values, color="#4477aa")
    ax.set_ylabel("% of h3 cells")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, format="jpg")
    plt.close(fig)
    return out_path
