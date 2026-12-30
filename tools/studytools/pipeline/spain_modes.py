"""Spain: commute mode shares on the study's cells, the finest source wins (``pycensus.compose``).

Columns ``{transit,motorized,active,walk}_commute_share`` and ``transit_over_motorized_share`` (transit / (transit + motorized)), each with
``_source`` and ``_resolution``; the two transit ones also ``_polygon_type`` and ``_survey_date``.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd

WITH_POLYGON_INFO = ("transit_commute_share", "transit_over_motorized_share")   # polygon type and date are kept only here
MEASURES = {
    "transit": "transit_commute_share",
    "motorized": "motorized_commute_share",
    "active": "active_commute_share",
    "walk": "walk_commute_share",
    "transit_motorized": "transit_over_motorized_share",
}


def join_mode_shares(h3_grid: gpd.GeoDataFrame, cache_dir: str | Path) -> gpd.GeoDataFrame:
    """``h3_grid`` with the Spain mode-share columns added.

    Raises:
        RuntimeError: No source has the transit share.
    """
    from pycensus import compose
    from pycensus.transport.mobility.regions.spain import transit_share

    cells = h3_grid["h3_cell"].to_numpy()
    out = [h3_grid]
    for measure, name in MEASURES.items():
        layers = transit_share.layers(cache_dir=str(cache_dir), measure=measure)
        if layers:
            col = compose.common_column(name, layers, cells).set_axis(h3_grid.index)
            out.append(col if name in WITH_POLYGON_INFO else col.drop(columns=[c for c in col.columns if c.endswith(("_polygon_type", "_survey_date"))]))
        elif measure == "transit_motorized":
            raise RuntimeError("no transit share source of Spain could be loaded")
    return pd.concat(out, axis=1)
