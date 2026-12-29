"""Check that the analysis date the pipeline picks is representative (`run_all.py --gtfs-only`).

Compares the trips of that date with the other working days, holidays and feed calendars.
Writes `gtfs_date_audit.csv` in `city_science_network/`; `verdict` is `OK` or says what to look at.
"""
from __future__ import annotations

import traceback
from collections.abc import Iterable
from pathlib import Path

import geopandas as gpd
from transitlos.transit import day_audit

ROOT = Path(__file__).resolve().parent.parent


def audit_city(key: str) -> list[dict]:
    """Audit the analysis date of one city: one row per feed group."""
    from code.city_config import CITY_CONFIGS

    city_dir = ROOT / key
    gtfs = city_dir / "gtfs"
    dirs = [str(p) for p in sorted(gtfs.iterdir()) if p.is_dir()] if gtfs.is_dir() else []
    if not dirs:
        return [{"city": key, "group": "-", "verdict": "NO GTFS FOUND"}]
    aoi = None
    if (city_dir / "aoi.gpkg").is_file():
        aoi = gpd.read_file(city_dir / "aoi.gpkg").to_crs(4326)
    groups = [(Path(d).name, [d]) for d in dirs] if CITY_CONFIGS[key].stops_per_feed else [("all feeds", dirs)]
    rows = []
    for label, group in groups:
        try:
            rows.append({"city": key, "group": label, **day_audit.audit(group, aoi)})
        except Exception as exc:
            msg = str(exc)
            if "No stops found inside AOI" in msg or "No trips found inside your aoi" in msg:
                verdict = "SKIPPED: no service inside the city AOI (the pipeline skips this feed too)"
            elif "Cannot determine date range" in msg:
                verdict = "SKIPPED: feed has no calendar.txt / calendar_dates.txt data (unusable)"
            else:
                verdict = f"AUDIT FAILED: {type(exc).__name__}: {msg[:150]}"
            rows.append({"city": key, "group": label, "n_feeds": len(group), "verdict": verdict, "note": traceback.format_exc()[-300:] if verdict.startswith("AUDIT") else ""})
    return rows


def audit_all(keys: Iterable[str]) -> list[dict]:
    """Audit the cities and merge the rows into `gtfs_date_audit.csv`."""
    import pandas as pd

    rows = []
    for key in keys:
        print(f"[gtfs-audit] {key}", flush=True)
        for row in audit_city(key):
            print(f"   {row.get('group', ''):28.28} picked {row.get('picked_date')} ({row.get('weekday')}) trips {row.get('trips_on_date')}"
                  f" / busiest {row.get('busiest_workday_trips')} | stops with service {row.get('stops_with_service_06_22')} -> {row['verdict']}", flush=True)
            rows.append(row)
    out = ROOT / "gtfs_date_audit.csv"
    new = pd.DataFrame(rows)
    if out.is_file():  # keep the rows of cities not audited this time (--cities)
        old = pd.read_csv(out)
        new = pd.concat([old[~old["city"].isin(new["city"])], new], ignore_index=True)
    new.to_csv(out, index=False)
    print(f"[gtfs-audit] wrote {ROOT / 'gtfs_date_audit.csv'}", flush=True)
    return rows
