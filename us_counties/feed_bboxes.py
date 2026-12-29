"""Lists the stop box of every feed of ``cache/us_gtfs`` in ``cache/us_feed_bboxes.csv``, writing missing boxes.

    python feed_bboxes.py [--overwrite]
"""
from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from pyGTFSHandler.downloaders.utils.feed_bbox import write_feed_bbox

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
US_GTFS = ROOT / "cache" / "us_gtfs"


def feeds() -> list[Path]:
    """Feed folders and zips of the US folder."""
    return [d for d in sorted(US_GTFS.iterdir()) if d.is_dir() or d.suffix == ".zip"]


def one(args: tuple[Path, bool]) -> tuple[str, dict | None]:
    """Writes one feed box; ``args`` is ``(path, overwrite)``."""
    p, ow = args
    m = write_feed_bbox(str(p), overwrite=ow)
    return str(p), m


def main() -> None:
    """Command line."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    fs = feeds()
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(one, [(f, a.overwrite) for f in fs], chunksize=8))
    with open(ROOT / "cache" / "us_feed_bboxes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["feed", "min_lon", "min_lat", "max_lon", "max_lat", "core_min_lon", "core_min_lat", "core_max_lon", "core_max_lat", "n_stops"])
        for p, m in res:
            if m:
                w.writerow([str(Path(p).relative_to(ROOT)), *m["bbox"], *m["bbox_core"], m["n_stops"]])
    print(len(fs), "feeds,", sum(1 for _, m in res if m), "with stops", file=sys.stderr)


if __name__ == "__main__":
    main()
