"""Files another place's comparison reads: ``<city>/compare/<area>.json``.

    python scoring/build_compare_packs.py CITY [CITY ...]     # after build_report.py (compare/los.json)

Cells of each area with the columns shared with another place, and their level of service per scoring and scenario (``transitlos.web.page_data``)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from transitlos.web import page_data

HERE = Path(__file__).resolve().parent.parent
DENSITY = "pop_workplaces_total_per_km2_buffer_1km"
CITIES = ["andorra", "beerseba", "boston", "concepcion", "gipuzkoa", "guadalajara", "hamburg", "san_francisco", "shanghai", "taipei", "toronto"]


def column_names(city: str) -> set[str]:
    """Columns of a city's page (empty when none)."""
    page = (HERE / city / "index.html").read_text(encoding="utf-8")
    i = page.find("window.__columnMeta = ")
    return set(json.JSONDecoder().raw_decode(page, i + len("window.__columnMeta = "))[0]) if i >= 0 else set()


def run(city: str, keep: set[str]) -> None:
    """Write the compare files of one city with the columns ``keep``."""
    d = HERE / city
    los = json.loads((d / "compare" / "los.json").read_text())
    full = d / "results" / "stats_full.json"   # every cell; stats_data.json is a sample
    stats = json.loads((full if full.is_file() else d / "results" / "stats_data.json").read_text())   # may hold NaN
    keep = keep | {DENSITY}   # the custom pack reads it (custom_pack.from_compare), on the page or not
    for p in page_data.compare_packs(d, stats, los, keep):
        print(city, p.stem, round(p.stat().st_size / 1e6, 1), "MB", flush=True)


def main() -> None:
    """Run the cities of the command line."""
    keep = page_data.shared_columns(column_names(c) for c in CITIES if (HERE / c / "index.html").is_file())
    for c in sys.argv[1:]:
        run(c, keep)


if __name__ == "__main__":
    main()
