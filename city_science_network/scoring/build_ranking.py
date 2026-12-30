"""Tables of the Ranking tab (``ranking/``, next to the city folders): one row per place and area.

    python scoring/build_ranking.py andorra boston

Also writes ``web/<city>/scen_levels.json`` and ``line_parts.json``."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {"level_of_service", "h3_cell", "lat", "lon", "area_m2"}
SCENARIOS = {"base": "base", "dial_x0.5": "dial", "goal_classes": "goal", "share_classes": "share"}


def write_levels(place: str, costs: dict) -> None:
    """Write ``web/<place>/scen_levels.json``: scenarios and network money at every level, for the top bar."""
    from transitlos.scenarios.city import money_by_area

    out = {"money": {}}
    for name, key in (("Fit", "fit"), ("Literature", "literature")):
        f = ROOT / place / "scoring" / f"scenarios_{key}.json"
        sc = json.loads(f.read_text()).get("scenarios", {}) if f.is_file() else {}
        out["money"] = out["money"] or money_by_area(costs.get("areas") or {}, sc)
        for k, g in SCENARIOS.items():
            for a, v in ((sc.get(k) or {}).get("areas") or {}).items():
                out.setdefault(name, {}).setdefault(a, {})[g] = {"los": round(v["los"], 3), "share": None if v.get("share") is None else round(v["share"], 5), "people": round(v["people"]), "veh": [round(float(x), 2) for x in v["vehicles"]]}
    f = ROOT / place / "web" / place / "scen_levels.json"
    if f.parent.is_dir():
        f.write_text(json.dumps(out, separators=(",", ":")))


def _add_predicted_share(rk: dict, places: list[str]) -> None:
    """Add the transit share the Fit scoring predicts for the UN metro area."""
    for p in places:
        f = ROOT / p / "web" / p / "scoring.json"
        row = next((r for r in (json.load(open(f)).get("table") or []) if r.get("city") == p), None) if f.is_file() else None
        if row and row.get("share_fit") is not None:
            for r in rk["levels"].get("metro", []):
                if r["id"] == p:
                    r["pred_share"] = round(float(row["share_fit"]), 4)


def _add_offer(rk: dict, places: list[str]) -> None:
    """Add network money, area size and Fit scenarios of each place and area; write its level and line files."""
    from run_scenarios import write_line_parts
    from transitlos.scenarios.city import money_by_area

    names = {"dial_x0.5": "dial", "goal_classes": "goal", "share_classes": "share"}
    for p in places:
        nc = json.load(open(ROOT / p / "results" / "network_costs.json")) if (ROOT / p / "results" / "network_costs.json").is_file() else {}
        sc = (json.load(open(ROOT / p / "scoring" / "scenarios_fit.json")).get("scenarios") or {}) if (ROOT / p / "scoring" / "scenarios_fit.json").is_file() else {}
        st, money = json.load(open(ROOT / p / "results" / "stats_data.json")), money_by_area(nc.get("areas") or {}, sc)
        for a, rows in rk["levels"].items():
            r = next((x for x in rows if x["id"] == p), None)
            if r is None:
                continue
            al = ((nc.get("areas") or {}).get(a) or {}).get("all") or {}
            f = lambda k: ((al.get(k) or {}).get("price"))   # noqa: E731  million USD at PPP
            if al:
                r["o_value"], r["o_maint"], r["o_annual"], r["o_run"] = f("construction"), f("maintenance"), f("annual"), f("service")
            b = (((sc.get("base") or {}).get("areas") or {}).get(a) or {}).get("los")   # Fit, people-weighted mean
            if b is not None:
                r["mean_population"] = r["median_population"] = round(float(b), 2)
            d = st.get(a) or {}
            if d.get("area_m2"):
                r["km2"] = float(sum(v for v in d["area_m2"] if v is not None)) / 1e6
            if a != "metro" and (((sc.get("base") or {}).get("areas") or {}).get(a) or {}).get("share") is not None:
                r["pred_share"] = round(sc["base"]["areas"][a]["share"], 4)
            if a in money:
                r["money"] = money[a]
            for k, g in names.items():
                e = sc.get(k)
                ar = ((e or {}).get("areas") or {}).get(a)
                if ar:
                    r["g_" + g + "_veh"] = [round(float(v), 2) for v in ar["vehicles"]]
                    r["g_" + g + "_dlos"] = round(ar["los_change"], 3)
                    if ar.get("share_change") is not None:
                        r["g_" + g + "_dsh"] = round(100 * ar["share_change"], 3)
        write_levels(p, nc)
        write_line_parts(p)


def _use_topbar_los(rk: dict) -> None:
    """Use the top bar's level of service of the UN metro area (``topbar_values.py``)."""
    tb = ROOT / "scoring" / "results" / "topbar_los.json"
    if tb.is_file():
        vals = json.load(open(tb))
        for r in rk["levels"].get("metro", []):
            if r["id"] in vals:
                for k in ("mean_population", "median_population", "mean_unweighted", "median_unweighted"):
                    if k in r:
                        r[k] = vals[r["id"]]


def main(places: list[str]) -> None:
    """Build the ranking of the places."""
    from transitlos.map.place_ranking import build_place_ranking

    cols = None
    for p in places:
        d = json.load(open(ROOT / p / "results" / "stats_data.json"))["metro"]
        ks = {k for k, v in d.items() if k not in SKIP and isinstance(v, list) and v and isinstance(v[0], (int, float))}
        cols = ks if cols is None else cols & ks
    cols = sorted(cols)
    weights = [c for c in cols if "workplaces" in c.lower()]
    path = build_place_ranking(str(ROOT / "ranking"), [{"key": p, "label": p.replace("_", " ").title()} for p in places], str(ROOT), weight_cols=weights, columns=cols + ["network_value_musd"])
    rk = json.load(open(path))
    _add_predicted_share(rk, places)
    _add_offer(rk, places)
    _use_topbar_los(rk)
    json.dump(rk, open(path, "w"), separators=(",", ":"))
    print("ranking:", path, len(cols), "columns")


if __name__ == "__main__":
    main(sys.argv[1:])
