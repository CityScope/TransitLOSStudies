"""Level-of-service to transit-share line of every city: ``results/share_r2.json`` and ``<city>/scoring/share_link.json``.

    python scoring/build_presets.py && python scoring/share_models.py [city ...]     # after cities_fit.py; others keep their entry

Line through each city's mean level and share (``transitlos.scoring.share_fit``); density and census strengths from ``results/city_models.json``.
Cities of ``AVERAGE`` have only a published average; ``LIKE`` borrows a slope. ``r2`` is measured on areas left out; ``offsets`` shift each unit's log-odds."""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_city_web as BW  # noqa: E402
from map_data import CITIES  # noqa: E402

from transitlos.scoring import share_fit as F  # noqa: E402

RESULTS = HERE / "scoring" / "results"
PRESETS = {"fit": "Fit", "literature": "Literature"}
AVERAGE = {"andorra": ("metro", None), "shanghai": ("central_city", "central_city_ring.gpkg")}      # published share in results/modal_split.json and its territory (None: whole place)
LIKE = {"shanghai": "taipei"}       # takes the slope of another city
FOLDS, FEW = 5, 15
TOP = 0.9       # the transit share that a level of service of 100 stands for


def _scores(city: str) -> dict:
    """``{scoring: cell scores 0-1}`` of a city's pack."""
    from transitlos.web.cellscore import cell_scores

    web = HERE / city / "web" / city
    return {p["name"]: np.maximum(cell_scores(web, p["params"]).astype(float), 0) / 100 for p in json.loads((HERE / "scoring" / "presets" / "city_score.json").read_text())}


def _people(city: str) -> np.ndarray:
    """People per cell of the pack."""
    from transitlos.web.page_data import read_meta

    web = HERE / city / "web" / city
    return np.fromfile(web / "cell_counts.bin", np.float32).reshape(-1, len(read_meta(web).get("count_columns") or [1]))[:, 0].astype(float)


def average_only(city: str, like: dict | None = None) -> dict:
    """Line through no service and the published share; ``like``: entry of another city whose slope it takes."""
    from geohierarchy.h3_vector import parents
    from transitlos.scoring.share_link import match_mean, match_mean_base

    of, area = AVERAGE[city]
    target = json.loads((HERE / city / "results" / "modal_split.json").read_text())[of]["transit_share"]
    pop = _people(city)
    if area:
        import geopandas as gpd
        import h3

        ring = gpd.read_file(HERE / city / area).geometry.iloc[0]
        pop = np.where(np.isin(parents(np.fromfile(HERE / city / "web" / city / "cell_h3.bin", np.uint64), 8), np.array([int(x, 16) for x in h3.geo_to_cells(ring, 8)], np.uint64)), pop, 0)
    s = _scores(city)
    lines = {k: match_mean_base(100 * s[n], pop, {"slope": like[k]["slope"], "base": 0.0}, target) if like else match_mean(100 * s[n], pop, {"slope": 1.0, "base": 0.0}, target) for k, n in PRESETS.items()}
    return {"units": 0, "published_share": target, **({"slope_of": LIKE[city]} if like else {}), **lines}


def left_out(S: np.ndarray, c: F.CityData, model: str = "los") -> float | None:
    """R² on areas left out of the line, in ``FOLDS`` folds.

    Args:
        S: Cell scores, 0-1.
        c: City data.
        model: Model name of ``share_fit.relate``.

    Returns:
        R², or None with fewer than ``FEW`` areas.
    """
    ok = np.flatnonzero(c.weight > 0)
    if len(ok) < FEW:
        return None
    fold, pred = np.full(len(c.obs), -1), np.zeros(len(c.obs))
    fold[ok] = np.random.default_rng(5).permutation(len(ok)) % FOLDS
    for k in range(FOLDS):
        pred = np.where(fold == k, F.relate(S, replace(c, weight=np.where(fold == k, 0.0, c.weight)), model)["pred"], pred)
    return F.r2(pred[ok], c.obs[ok], c.weight[ok])


def city_data(city: str, models: dict) -> tuple:
    """Data of a city with areas.

    Args:
        city: City folder name.
        models: ``results/city_models.json``.

    Returns:
        ``(ids, cells kept, unit remap, {scoring: CityData}, lon, lat)``.
    """
    from geohierarchy.h3_vector import cell_centres

    web, pop = HERE / city / "web" / city, _people(city)
    su = BW._share_units(city, web)
    remap, ids, obs, w, _ = su
    unit = BW._unit_of_cells(su, np.fromfile(web / "cell_bg.bin", np.int32))
    keep = (unit >= 0) & (pop > 0)
    unit, pop, n = unit[keep], pop[keep], len(ids)
    lat, lon = cell_centres(np.fromfile(web / "cell_h3.bin", np.uint64)[keep])
    people = np.bincount(unit, pop, n)
    lon, lat = (np.where(people > 0, np.bincount(unit, pop * x, n) / np.maximum(people, 1e-12), x.mean()) for x in (lon, lat))
    w = np.where(people > 0, w, 0.0)
    m = models.get(city)
    at = {a: i for i, a in enumerate(m["ids"])} if m else {}
    j = np.array([at.get(a, -1) for a in ids])
    any_, out = m or next(iter(models.values())), {}
    for name in PRESETS.values():
        moved, (km, around) = {}, any_["around"][name]
        for model, v in (m["moved"][name] if m else {}).items():
            v = np.asarray(v)[j]
            moved[model] = np.where(j >= 0, v, np.average(v[j >= 0], weights=np.maximum(w[j >= 0], 1e-9)))
        out[name] = F.CityData(unit, pop, np.asarray(obs, float), w, F.neighbours(lon, lat, km), around, m["base"][name] if m else 0.0, moved)
    return ids, keep, remap, out, lon, lat


def fitted(city: str) -> dict:
    """Line of a city with areas; writes its ``share_link.json``."""
    from transitlos.web.page_data import read_meta

    models = json.loads((RESULTS / "city_models.json").read_text())
    ids, keep, remap, data, lon, lat = city_data(city, models)
    s, m = _scores(city), models.get(city)
    r2 = dict(m["r2"]) if m else {"none": {}}
    out = {"units": int((data["Fit"].weight > 0).sum())}
    for key, name in PRESETS.items():
        S, c = s[name][keep], data[name]
        line = F.relate(S, c, "census" if m else "los")
        if not m:
            v = left_out(S, c)
            r2[name] = {"los": None if v is None else round(v, 4)}
        best = r2[name].get("census", r2[name]["los"])
        out[key] = {"slope": round(line["slope"], 5), "base": round(line["base"], 5), **({} if best is None else {"r2_share_map": best})}
        if name == "Fit":
            off, c0 = F.shifts(S, c, line), c
    if r2["Fit"].get("los") is not None:
        out["r2"] = r2
    around = (models.get(city) or next(iter(models.values())))["around"]["Fit"]
    model = {"lon": lon.round(4).tolist(), "lat": lat.round(4).tolist(), "around": around, "base": c0.base, "moved": {k: v.round(4).tolist() for k, v in c0.moved.items()}}
    offsets = {str(g): round(float(off[a]), 4) for g, a in zip(read_meta(HERE / city / "web" / city)["bg_ids"], remap) if a >= 0}
    (HERE / city / "scoring" / "share_link.json").write_text(json.dumps({"offsets": offsets, "ids": ids, "model": model}, separators=(",", ":")))
    return out


def _line_mean(city: str) -> tuple:
    """Mean Fit level of a city and the share of its line there."""
    line = (average_only(city, run(LIKE[city])[1]) if city in LIKE else run(city)[1])["fit"]
    level = float(np.average(_scores(city)["Fit"], weights=_people(city)))
    return level, line["base"] + line["slope"] * level


def scale() -> float:
    """Factor of the preset levels so the mean level of the cities is their mean transit share / ``TOP``."""
    with ProcessPoolExecutor(4) as ex:
        level, share = np.mean(list(ex.map(_line_mean, list(CITIES))), axis=0)
    return share / TOP / level


def run(city: str) -> tuple:
    """``(city, its entry)``."""
    return city, average_only(city) if city in AVERAGE else fitted(city)


def main() -> None:
    """Write ``share_r2.json`` for all or the given cities."""
    f, asked = RESULTS / "share_r2.json", [c for c in CITIES if c in sys.argv[1:]] or list(CITIES)
    old = json.loads(f.read_text()) if len(asked) < len(CITIES) else {}
    with ProcessPoolExecutor(4) as ex:
        new = dict(ex.map(run, [c for c in asked if c not in LIKE]))
    for c in (c for c in asked if c in LIKE):
        new[c] = average_only(c, new.get(LIKE[c]) or old[LIKE[c]])
    res = {c: new.get(c) or old[c] for c in CITIES if c in new or c in old}
    f.write_text(json.dumps(res, indent=1))
    for c, r in res.items():
        print(f"{c:14s} {r['units']:5d} areas", *(f"{n}: slope {r[k]['slope']:.3f} base {r[k]['base']:.3f} R2 {r[k].get('r2_share_map')}" for k, n in PRESETS.items()), sep="  ", flush=True)


if __name__ == "__main__":
    main()
