"""Unpacks the NAP zips of ``cache/gtfs/spain_nap`` into ``data/gtfs_dirs/<feed_id>/``.

    python unpack_gtfs.py   # skips unpacked feeds and feeds of only planes or ferries

Expired feeds are unpacked too. ``<feed_id>_lost`` holds only the lines of the older file that ``<feed_id>`` no longer runs.
"""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "cache" / "gtfs" / "spain_nap"
DST = HERE / "data" / "gtfs_dirs"
SKIP_MODES = ("aéreo", "aereo", "marítimo", "maritimo")


def main() -> None:
    """Unpacks the feeds listed in the manifest."""
    from pyGTFSHandler.utils.lost_lines import lost_lines, write_lines

    m = pd.read_csv(SRC / "manifest.csv")
    m = m[m["status"].isin(["ok", "ok_expired"])]
    m = m.assign(lost=m["feed_id"].astype(str).str.endswith("_lost")).sort_values("lost", kind="stable")   # after the feed they are compared with
    DST.mkdir(exist_ok=True)
    for _, r in m.iterrows():
        modes = [w.strip().lower() for w in str(r["modes"]).split(";")]
        if all(any(k in w for k in SKIP_MODES) for w in modes):
            continue
        d = DST / str(r["feed_id"])
        if (d / "stops.txt").exists():
            continue
        tmp = DST / f".{r['feed_id']}.part"
        with zipfile.ZipFile(SRC / r["file"]) as z:
            if not any(n.endswith("stop_times.txt") for n in z.namelist()):   # (published without its timetable)
                print("no timetable", r["feed_id"], r["name"], flush=True)
                continue
            z.extractall(tmp)
        sub = [p for p in tmp.iterdir()]
        root = sub[0] if len(sub) == 1 and sub[0].is_dir() else tmp   # a zip with one folder inside
        if r["lost"]:
            write_lines(root, lost_lines(DST / str(r["feed_id"]).removesuffix("_lost"), root), d)
            shutil.rmtree(tmp)
        else:
            root.rename(d) if root != tmp else tmp.rename(d)
            if tmp.exists():
                tmp.rmdir()
        print("unpacked", r["feed_id"], flush=True)


if __name__ == "__main__":
    main()
