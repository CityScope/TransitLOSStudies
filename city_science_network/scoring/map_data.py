"""Precomputed scoring data of a city's map: ``<city>/web/<city>/scoring.json`` (written through ``build_city_web.py``).

Per scoring: route changes and cost of the scenarios, share mapping and R². Plus one table row per city for the Scoring tab. Missing items are left out."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from transitlos.scenarios.city import money_by_area
from transitlos.scoring.share_link import share_of

HERE = Path(__file__).resolve().parent.parent
RESULTS = HERE / "scoring" / "results"
CITIES = ["andorra", "beerseba", "boston", "concepcion", "gipuzkoa", "guadalajara", "hamburg", "san_francisco", "shanghai", "taipei", "toronto"]
LABEL = {"fit": "Fit", "literature": "Literature"}
SCEN = {"dial": "dial_x0.5", "goal": "goal_classes", "share": "share_classes"}


def _load(p: Path) -> dict | None:
    """JSON of a file, None when missing."""
    return json.loads(p.read_text()) if p.is_file() else None


def _published() -> dict:
    """``{city: {area: observed transit share}}`` of ``results/modal_split.json``."""
    from transitlos.map.place_ranking import AREAS

    split = {c: _load(HERE / c / "results" / "modal_split.json") or {} for c in CITIES}
    return {c: {a: e["transit_share"] for a, e in m.items() if a in AREAS and e.get("transit_share") is not None} for c, m in split.items() if m}


def share_mapping(share: dict, city: str, key: str, sc: dict | None) -> dict | None:
    """Line of a city from level of service to transit share.

    Args:
        share: ``results/share_r2.json``.
        city: City folder name.
        key: ``fit`` or ``literature``.
        sc: Scenarios computed for that scoring.

    Returns:
        ``{slope, base, r2_share_map}``, or None.
    """
    m = {k: v for k, v in ((share.get(city) or {}).get(key) or {}).items() if k in ("slope", "base", "r2_share_map") and v is not None}
    if "slope" not in m:
        return None
    m["slope"] = ((sc or {}).get("link") or {}).get("slope", m["slope"])   # calibrated to the metro share by run_scenarios.py
    return m


def city_curve(m: dict | None, los: float | None, observed: float | None) -> list | None:
    """Transit share of a city by its mean level of service, through the share without service and today.

    Args:
        m: Share mapping.
        los: Mean level of service today, 0-100.
        observed: Share today, 0-1.

    Returns:
        ``[[level, share], ...]``, or None.
    """
    if not m or not los or not observed or observed <= m["base"]:
        return None
    x = np.linspace(0, 100, 41)
    return [[round(float(p), 1), round(float(q), 4)] for p, q in zip(x, share_of(x, {"base": m["base"], "slope": (observed - m["base"]) / los * 100}))]


def city_part(city: str, share: dict, pub: dict) -> dict:
    """Scenarios per scoring and share mapping of one city.

    Args:
        city: City folder name.
        share: ``results/share_r2.json``.
        pub: Observed shares.

    Returns:
        The ``scorings`` of ``scoring.json``.
    """
    out: dict = {"scorings": {}}
    for key, name in LABEL.items():
        sc = _load(HERE / city / "scoring" / f"scenarios_{key}.json")
        if not sc:
            continue
        e: dict = {}
        for k, sk in SCEN.items():
            s = (sc.get("scenarios") or {}).get(sk)
            if not s:
                continue
            e[k] = {"cost_usd": s.get("cost_usd"), "vehicles": s.get("vehicles")}
            if s.get("route_factors"):
                e[k]["factors"] = s["route_factors"]
        m = share_mapping(share, city, key, sc)
        if m:
            e["share_mapping"] = m
        out["scorings"][name] = e
    return out


def _add_facts(row: dict, c: str, sh: dict) -> dict:
    """Add value, areas, size, people and price facts to a row; returns the city's network costs."""
    nc = _load(HERE / c / "results" / "network_costs.json") or {}
    al = (((nc.get("areas") or {}).get("metro") or {}).get("all")) or {}
    if al.get("construction"):
        row["value_musd"] = al["construction"].get("price") or 0   # million USD at PPP, vehicles included
    if (sh.get("units") or 0) > 0:
        row["n_areas"] = int(sh["units"])   # areas behind the fit and R2
    stt = (_load(HERE / c / "results" / "stats_data.json") or {}).get("metro") or {}
    if stt.get("area_m2"):
        row["km2"] = sum(v for v in stt["area_m2"] if v is not None) / 1e6
    if stt.get("population"):
        row["people_all"] = sum(v for v in stt["population"] if v is not None)
    cr = _load(HERE / c / "web" / c / "costs_rates.json") or {}   # costs are USD at PPP; real = x price level, income adjusted = / mean income
    if cr.get("price_level") is not None:
        row["price_level"] = cr["price_level"]
    if cr.get("mean_income") is not None and cr["mean_income"] == cr["mean_income"]:
        row["mean_income"] = cr["mean_income"]
    return nc


def _scenarios(f: dict | None, li: dict | None) -> dict:
    """Level, share, vehicles and people of the base and scenarios per scoring (UN metro area)."""
    scen = {}
    for key, sc in (("Fit", f), ("Literature", li)):   # base and three scenarios
        e = {}
        for k, sk in (("base", "base"), ("dial", "dial_x0.5"), ("goal", "goal_classes"), ("share", "share_classes")):
            x = ((sc or {}).get("scenarios") or {}).get(sk)
            m = ((x or {}).get("areas") or {}).get("metro")
            if m:
                e[k] = {"los": m.get("los"), "share": m.get("share"), "veh": m.get("vehicles"), "people": m.get("people")}
        if e:
            scen[key] = e
    return scen


def table(share: dict, pub: dict) -> list:
    """One row per city: R², observed and predicted share, money and scenarios of the UN metro area."""
    rows = []
    for c in CITIES:
        f, li = _load(HERE / c / "scoring" / "scenarios_fit.json"), _load(HERE / c / "scoring" / "scenarios_literature.json")
        if not f and not li:
            continue
        sh = share.get(c) or {}
        row = {"city": c, "observed": (pub.get(c) or {}).get("metro")}   # none for Shanghai: its share is of the central city
        for key, sc in (("fit", f), ("literature", li)):
            m = ((sc or {}).get("scenarios") or {}).get("base", {}).get("areas", {}).get("metro") or {}
            row["r2_" + key] = (sh.get(key) or {}).get("r2_share_map")
            row["share_" + key] = m.get("share")
            row["los_" + key] = m.get("los")
        if sh.get("r2"):    # R2 per model, from share_models.py
            row["r2"] = {k: {m: round(v, 3) for m, v in e.items()} for k, e in sh["r2"].items()}
        nc = _add_facts(row, c, sh)
        scen = _scenarios(f, li)
        money = money_by_area(nc.get("areas") or {}, (f or {}).get("scenarios") or {})
        if "metro" in money:
            row["money"] = money["metro"]
        row["scen"] = scen
        curves = {n: city_curve(share_mapping(share, c, k, q), row.get("los_" + k), row.get("observed") or row.get("share_" + k))
                  for n, k, q in (("Fit", "fit", f), ("Literature", "literature", li))}
        row["curve"] = {n: v for n, v in curves.items() if v}   # graph comparing the cities
        rows.append({k: v for k, v in row.items() if v is not None})
    return rows


def write(city: str, web: Path) -> None:
    """Write ``scoring.json`` into the web folder."""
    share = _load(RESULTS / "share_r2.json") or {}
    pub = _published()
    d = city_part(city, share, pub)
    d["table"] = table(share, pub)
    (web / "scoring.json").write_text(json.dumps(d))
    print(f"{city}: scoring.json ({', '.join(d['scorings']) or 'no scenarios'}; {len(d['table'])} cities in the table)", flush=True)
