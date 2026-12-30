"""Unpacks the NAP zips of ``cache/gtfs/spain_nap`` into ``data/gtfs_dirs/<feed_id>/``.

    python unpack_gtfs.py   # skips unpacked feeds and feeds of only planes or ferries

Expired feeds are unpacked too. ``<feed_id>_lost`` holds only the lines of the older file that ``<feed_id>`` no longer runs.
"""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    """Unpacks the feeds listed in the manifest."""
    from pyGTFSHandler.downloaders.spain.mirror import unpack

    unpack(HERE.parent / "cache" / "gtfs" / "spain_nap", HERE / "data" / "gtfs_dirs")


if __name__ == "__main__":
    main()
