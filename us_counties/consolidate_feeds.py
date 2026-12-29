"""One folder for the feeds of the whole US: ``cache/us_gtfs/<feed>/``, each with its stop box.

    python consolidate_feeds.py

Unpacks ``cache/us_extra_feeds/*.zip`` into it. States take feeds by their stops (``transitlos.transit.feed_select.feeds_for_area``).
"""
from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

from pyGTFSHandler.downloaders.utils.feed_bbox import write_feed_bbox

ROOT = Path(__file__).resolve().parent.parent
US_GTFS = ROOT / "cache" / "us_gtfs"


def main() -> None:
    """Unpacks the extra feeds and writes the stop boxes."""
    US_GTFS.mkdir(parents=True, exist_ok=True)
    n = 0
    for z in sorted((ROOT / "cache" / "us_extra_feeds").glob("*.zip")):
        dst = US_GTFS / z.stem
        if not dst.exists():
            try:
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(dst)
                n += 1
            except zipfile.BadZipFile:
                shutil.rmtree(dst, ignore_errors=True)
                print("unreadable:", z.name, file=sys.stderr)
    for d in sorted(US_GTFS.iterdir()):
        if d.is_dir():
            write_feed_bbox(str(d))
    print(n, "feeds added;", sum(1 for d in US_GTFS.iterdir() if d.is_dir()), "in", US_GTFS, file=sys.stderr)


if __name__ == "__main__":
    main()
