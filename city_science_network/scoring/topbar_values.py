"""People-weighted mean level of service of the UN metro area of every city, per scoring (no station in reach counts 0).

    python scoring/topbar_values.py [city ...]     # after bake_stats.py

Writes ``results/topbar_los.json`` (Fit), ``results/topbar_los_both.json`` and ``<city>/first_bar.json`` (top bar while the page loads)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from transitlos.web import first_bar

HERE = Path(__file__).resolve().parent
CITIES = ["andorra", "beerseba", "boston", "concepcion", "gipuzkoa", "guadalajara", "hamburg", "san_francisco", "shanghai", "taipei", "toronto"]
COLUMNS = {"Fit": "level_of_service", "Literature": "level_of_service_literature"}
OUT = HERE / "results" / "topbar_los.json"
BOTH = HERE / "results" / "topbar_los_both.json"


def network_usd(costs: Path) -> float | None:
    """Market value (USD) of the metro network, None without costs."""
    value = json.loads(costs.read_text())["areas"].get("metro", {}).get("all", {}).get("construction", {}).get("real") if costs.is_file() else None
    return value * 1e6 if value else None


def main(cities: list) -> None:
    """Write the values of the cities."""
    both = json.loads(BOTH.read_text()) if BOTH.is_file() else {}
    for c in cities:
        f = HERE.parent / c / "results" / "stats_data.json"
        d = json.loads(f.read_text(encoding="utf-8")).get("metro") if f.is_file() else None
        if not d:
            continue
        people = [w or 0 for w in d["population"]]
        v = {s: round(sum(w * (x or 0) for w, x in zip(people, d[k])) / sum(people), 2) for s, k in COLUMNS.items() if d.get(k)}
        if "Fit" in v:
            (HERE.parent / c / "first_bar.json").write_text(json.dumps({"name": "Base", "html": first_bar.html(v["Fit"], sum(people), network_usd(f.with_name("network_costs.json")))}))
        if v:
            both[c] = v
            print(c, v, flush=True)
    OUT.write_text(json.dumps({c: v["Fit"] for c, v in both.items() if "Fit" in v}, indent=1))
    BOTH.write_text(json.dumps(both, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or CITIES)
