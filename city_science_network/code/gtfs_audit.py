"""The feeds, area and grouping of each city for the analysis-date check (``transitlos.transit.day_audit``, ``run_all.py --gtfs-only``).

The check writes ``gtfs_date_audit.csv`` in ``city_science_network/``; ``verdict`` is ``OK`` or says what to look at.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def city_inputs(key: str) -> tuple[Path, Path, bool]:
    """Feed folder, area file and whether each feed is audited alone."""
    from code.city_config import CITY_CONFIGS

    return ROOT / key / "gtfs", ROOT / key / "aoi.gpkg", CITY_CONFIGS[key].stops_per_feed
