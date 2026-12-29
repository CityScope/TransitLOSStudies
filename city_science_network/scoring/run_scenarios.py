"""Scenario results of a city for the Fit and Literature scorings (``transitlos.scenarios.city``).

    python scoring/run_scenarios.py CITY [CITY ...] [--fit | --literature]     # <city>/scoring/scenarios_<fit|literature>.json

Per area: level of service (0-100), transit share, their change, vehicles and cost (USD). Scenarios: ``dial_x0.5`` (all headways halved),
``goal_classes`` and ``share_classes`` (cheapest changes meeting the goal of each urbanization class)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from transitlos.access import city_net as CN
from transitlos.scenarios import city as SC
from transitlos.scoring import params as sc
from transitlos.scoring.share_link import match_mean

HERE = Path(__file__).resolve().parent.parent
PRESETS = HERE / "scoring" / "presets" / "city_score.json"
SHARE = Path(sys.argv[0]).resolve().parent / "results" / "share_r2.json"
from map_data import _published  # noqa: E402

PUB = _published()
AREAS = {"metro": "un_metro.gpkg", "core": "core.gpkg", "official": "metro_official.gpkg", "municipality": "municipality.gpkg"}
COUNTRY = {"andorra": "AD", "beerseba": "IL", "boston": "US", "concepcion": "CL", "gipuzkoa": "ES", "guadalajara": "MX", "hamburg": "DE", "san_francisco": "US", "shanghai": "CN", "taipei": "TW", "toronto": "CA"}


def area_people(net: CN.CityNet, d: Path) -> dict:
    """``transitlos.scenarios.city.area_people`` of every area of the statistics."""
    f = d / "results" / "stats_full.json"
    stats = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
    return {a: SC.area_people(net.h3, net.pop, t["h3_cell"], t["population"]) for a, t in stats.items() if a in AREAS and isinstance(t.get("h3_cell"), list) and t["h3_cell"]}


def cell_offsets(city: str, n: int) -> np.ndarray:
    """Log-odds shift of the share of each of the ``n`` cells (that of its unit); zeros without units."""
    import build_city_web as BW

    web = HERE / city / "web" / city
    su = BW._share_units(city, web)
    if su is None or not (web / "cell_bg.bin").is_file():
        return np.zeros(n)
    u = BW._unit_of_cells(su, np.fromfile(web / "cell_bg.bin", np.int32))
    return np.where(u >= 0, np.asarray(su[4], float)[np.maximum(u, 0)], 0.0) if len(u) == n else np.zeros(n)


def write_line_parts(city: str) -> None:
    """Write ``web/<city>/line_parts.json``: the part of each line's people living in each area."""
    d, f = HERE / city, HERE / city / "web" / city / "line_parts.json"
    if f.parent.is_dir():
        net = CN.CityNet.load(d)
        parts = SC.line_parts(net, range(net.n_routes), SC.area_masks(net.h3, {k: d / g for k, g in AREAS.items()}), area_people(net, d))
        f.write_text(json.dumps({a: [round(float(x), 4) for x in v] for a, v in parts.items()}, separators=(",", ":")))


def run(city: str, only: str = "") -> None:
    """Write the scenarios of one city; ``only``: ``fit`` or ``literature``."""
    d = HERE / city
    net = CN.CityNet.load(d)
    R = CN.route_table(net, d)
    masks, whole = SC.area_masks(net.h3, {k: d / f for k, f in AREAS.items()}), area_people(net, d)
    presets = {p["name"]: sc.ScoreParams.from_json(json.dumps(p["params"])) for p in json.loads(PRESETS.read_text())}
    links = json.loads(SHARE.read_text()).get(city, {}) if SHARE.is_file() else {}
    off, f = cell_offsets(city, len(net.pop)), d / "web" / city / "cell_class.bin"
    classes = np.fromfile(f, np.uint8) if f.is_file() else None
    for name, key in (("Fit", "fit"), ("Literature", "literature")):
        if only and key != only:
            continue
        params, link = presets[name], None
        level = net.cell_scores(params)
        if key in links:
            link = {k: links[key][k] for k in ("slope", "base")}
        observed = (PUB.get(city) or {}).get("metro")
        if link and city not in ("shanghai", "andorra") and "metro" in masks and observed is not None and net.pop[masks["metro"]].sum() > 0:
            # slope that gives the metro area its published share, with the cell shifts
            m = masks["metro"]
            link = {**match_mean(level[m], net.pop[m], link, observed, off[m], digits=15), "slope_units": link["slope"]}
        out = {"scoring": name, "city": city, "routes": len(R), "link": link, "scenarios": SC.scenarios(net, R, params, classes, COUNTRY[city], masks, link, off, whole, level)}
        (d / "scoring" / f"scenarios_{key}.json").write_text(json.dumps(out, indent=1))
        print(city, name, {a: (round(v["los"], 1), round(v["los_change"], 1)) for a, v in out["scenarios"]["dial_x0.5"]["areas"].items()}, flush=True)


def main() -> None:
    """Run the cities of the command line."""
    keys = [a[2:] for a in sys.argv[1:] if a.startswith("--")]   # --fit, --literature
    for c in (a for a in sys.argv[1:] if not a.startswith("--")):
        run(c, keys[0] if keys else "")


if __name__ == "__main__":
    main()
