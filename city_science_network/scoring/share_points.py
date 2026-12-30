"""Areas with a real transit share behind the fit, as dots of the graph "transit share by level of service".

    python scoring/share_points.py     # after build_city_web.py; share_points.json here and per city, places.json per page

``{scoring: {city: [level 0-100, share 0-1, weight, ...]}, "where": {city: [[place, lon, lat]]}, "by": [{key, name, names, colors, of}]}``."""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from map_data import CITIES  # noqa: E402

FILE = "share_points.json"
# areas of the observed transit share: the text of the page, by the start of their id where a city has two kinds
LEVELS = {"andorra": "Parish", "beerseba": "Statistical area", "boston": "Block group", "san_francisco": "Block group", "concepcion": "Census block", "toronto": "Dissemination area",
          "gipuzkoa": {"auzoa": "Neighborhood", "": "Comarca"}, "guadalajara": "District", "hamburg": {"bezirk": "District", "": "County"}, "taipei": {"district": "District", "": "Survey zone"}}
NO_FEED = {"guadalajara": 5.0}      # units with a literature score below this have no feed


def fit_cells(city: str) -> dict | None:
    """Areas of the fit and their populated cells.

    Args:
        city: City folder name.

    Returns:
        Areas: ``ids``, ``share``, ``weight``, ``walk``, ``fit_share``, ``fit_weight``, ``fold``; cells: ``h3``, ``area``, ``pop``, ``score`` {scoring: 0-100}. None without areas.
    """
    import build_city_web as BW
    from studytools import fit_data as FB
    import geopandas as gpd
    from transitlos.access.items import assign_units
    from transitlos.web.cellscore import cell_scores
    from transitlos.web.page_data import read_meta

    web, f = HERE / city / "web" / city, HERE / city / "scoring" / "fit" / "units.parquet"
    found = BW._share_units(city, web)
    if found is None or not f.is_file():
        return None
    remap, ids, share, weight, _ = found
    area_of = {str(g): a for g, a in zip(read_meta(web)["bg_ids"], remap) if a >= 0}
    units = gpd.read_parquet(HERE / city / "results" / "outcomes.parquet").to_crs(4326)
    units = units[np.isfinite(units["share_tc"])].reset_index(drop=True)
    cells = FB._cells(city)      # every populated cell; the page's files hold only those near a station
    unit = assign_units(cells["h3"], units)
    of_unit = units["GEOID"].astype(str).map(area_of).fillna(-1).to_numpy(int)
    fit = pd.read_parquet(f, columns=["GEOID", "share", "weight", "los_default", "fold"])
    if city in NO_FEED:      # not reached by the feeds
        of_unit[units["GEOID"].astype(str).isin(set(fit.loc[fit["los_default"] < NO_FEED[city], "GEOID"].astype(str)))] = -1
    known = (of_unit >= 0) & np.isfinite(pd.to_numeric(units["walk_share"]).to_numpy(float))
    n = np.where(np.isfinite(units["n"].to_numpy(float)), units["n"].to_numpy(float), 1.0) * known
    of, trips = np.maximum(of_unit, 0), np.bincount(np.maximum(of_unit, 0), n, len(ids))
    walk = np.where(trips > 0, np.bincount(of, n * np.nan_to_num(units["walk_share"].to_numpy(float)), len(ids)) / np.maximum(trips, 1e-9), np.nan)
    fold = fit.assign(area=fit["GEOID"].astype(str).map(area_of)).dropna(subset="area").groupby("area")["fold"].agg(lambda x: x.mode().iloc[0]).reindex(range(len(ids))).fillna(0)
    f = fit.assign(area=fit["GEOID"].astype(str).map(area_of)).dropna(subset=["area", "share", "weight"])
    people = np.bincount(f["area"].astype(int), f["weight"], len(ids))
    fitted = np.where(people > 0, np.bincount(f["area"].astype(int), f["weight"] * f["share"], len(ids)) / np.maximum(people, 1e-9), np.nan)
    area = np.where(unit >= 0, of_unit[np.maximum(unit, 0)], -1)
    pop = cells["pop"].to_numpy(float)
    k = (area >= 0) & (pop > 0)
    h3 = np.array([int(h, 16) for h in cells["h3"]], np.uint64)[k]
    at = pd.Index(np.fromfile(web / "cell_h3.bin", np.uint64)).get_indexer(h3)
    score = {p["name"]: np.where(at >= 0, np.minimum(cell_scores(web, p["params"]), 100)[np.maximum(at, 0)], 0.0) for p in json.loads((HERE / "scoring" / "presets" / "city_score.json").read_text())}
    return {"ids": ids, "share": np.asarray(share, float), "weight": np.asarray(weight, float), "walk": walk, "fit_share": fitted, "fit_weight": people, "fold": fold.to_numpy(int), "h3": h3, "area": area[k], "pop": pop[k], "score": score}


ADMIN = {"guadalajara": (6,), "shanghai": (6,), "taipei": (7, 8), "andorra": (7,), "hamburg": (4, 6, 8, 9), "toronto": (6, 8), "san_francisco": (6, 8)}      # OSM admin levels of the municipalities (8 elsewhere)
# name of the centre when it differs from the city's
CENTRES = {"gipuzkoa": "Donostia", "beerseba": "Beersheba", "andorra": "Andorra la Vella", "san_francisco": "San Francisco"}


def places(city: str) -> tuple:
    """``(places, municipalities, centre)`` in metres; writes the page's ``places.json``."""
    import unicodedata

    import geopandas as gpd
    from geohierarchy.h3_vector import cell_centres
    from transitlos.web.area_names import load_names, write_places

    sys.path.insert(0, str(HERE))
    from code.city_config import CITY_CONFIGS

    web = HERE / city / "web" / city
    lat, lon = cell_centres(np.fromfile(web / "cell_h3.bin", np.uint64))
    box = (lon.min() - 0.03, lat.min() - 0.03, lon.max() + 0.03, lat.max() + 0.03)
    crs = gpd.GeoSeries(gpd.points_from_xy(box[::2], box[1::2]), crs=4326).estimate_utm_crs()
    found, towns = (t.to_crs(crs) for t in load_names(box, HERE.parent / "cache" / "osm" / CITY_CONFIGS[city].pbf_filename, ADMIN.get(city, (8,))))
    plain = lambda s: unicodedata.normalize("NFD", s).encode("ascii", "ignore").decode().lower()      # noqa: E731
    want = plain(CENTRES.get(city, city.replace("_", " ")))
    hit = found[found["kind"].isin(["city", "town"]) & found["name"].map(plain).str.contains(want, regex=False)]
    centre = (hit.geometry.iloc[0].x, hit.geometry.iloc[0].y) if len(hit) else None
    small = found[found["kind"] != "city"].reset_index(drop=True)
    write_places(web / "places.json", small, towns, centre)
    return found, towns, centre


def where(h3: np.ndarray, area: np.ndarray, pop: np.ndarray, n: int, names: tuple) -> list:
    """``[text, lon, lat]`` of every area: neighbourhood, municipality and way from the centre.

    Args:
        h3: Cell ids.
        area: Area index per cell.
        pop: People per cell.
        n: Number of areas.
        names: Result of :func:`places`.

    Returns:
        One entry per area.
    """
    import geopandas as gpd
    from geohierarchy.h3_vector import cell_centres
    from transitlos.web.area_names import describe, middle_cells

    lat, lon = cell_centres(h3)
    pts = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs=4326).to_crs(names[0].crs)
    xy = np.column_stack([pts.x, pts.y])
    at = middle_cells(xy, pop, area, n)
    return [[t, round(float(lon[i]), 4), round(float(lat[i]), 4)] if i >= 0 else ["", None, None] for t, i in zip(describe(xy, pop, area, n, *names), at)]


def census(city: str, c: dict, n: int) -> pd.DataFrame:
    """Settlement class and census means of a city's areas.

    Args:
        city: City folder name.
        c: Result of :func:`fit_cells`.
        n: Number of areas.

    Returns:
        One row per area.
    """
    import pyarrow.parquet as pq
    from geohierarchy.h3_vector import cell_text
    from transitlos.scoring import share_groups as G

    f = HERE / city / "results" / "downloads" / "h3_res11.parquet"
    have = [k for k in G.COLUMNS if k in pq.read_schema(f).names]
    t = pd.read_parquet(f, columns=["h3_cell", *have]).drop_duplicates("h3_cell").set_index("h3_cell").reindex(np.asarray(cell_text(c["h3"])).astype(str))
    return G.area_means(c["area"], c["pop"], t[[k for k in have if k not in (G.SMOD, "walk_commute_share")]], n).assign(walk_share=c["walk"], smod=G.main_class(c["area"], c["pop"], t[G.SMOD].to_numpy(float), n))


def survey_areas(city: str, c: dict, folder: Path, places_of: list) -> int:
    """Writes the survey areas of a city's page (``transitlos.web.survey_areas``).

    Args:
        city: City folder name.
        c: Result of :func:`fit_cells`.
        folder: The page's data folder.
        places_of: Result of :func:`where`, the names of the areas whose survey gives none.

    Returns:
        Number of areas.
    """
    import geopandas as gpd
    from transitlos.web import survey_areas as S

    u = gpd.read_parquet(HERE / city / "results" / "outcomes.parquet").to_crs(4326)
    u = u[np.isfinite(u["share_tc"])].reset_index(drop=True)
    level = LEVELS[city]
    if isinstance(level, dict):
        level = [next(v for k, v in level.items() if str(g).startswith(k)) for g in u["GEOID"]]
    walk, active = u["walk_share"].to_numpy(float), u["active_share"].to_numpy(float)
    text = {str(i): t[0].split(" · ")[0] for i, t in zip(c["ids"], places_of)}
    if city == "taipei":      # whole districts
        text = {k: v.split(", ")[-1] for k, v in text.items()}
    own = u["name"].fillna("").astype(str) if "name" in u else [""] * len(u)
    a = gpd.GeoDataFrame({"level": level, "name": [n or text.get(str(g), "") for n, g in zip(own, u["GEOID"])], "share": u["share_tc"], "year": u["year"], "walk": np.where(np.isfinite(walk), walk, active),
                          "walk_kind": np.where(np.isfinite(walk), "walk", "active")}, geometry=u.geometry, crs=u.crs)
    return S.write(folder, a, pd.DataFrame({"h3": c["h3"], "pop": c["pop"], **c["score"]}), list(c["score"]))


def points(city: str) -> dict:
    """Dots, places and census of a city; empty without areas."""
    names, c = places(city), fit_cells(city)
    if c is None:
        f = HERE / city / "web" / city / "survey_areas" / "index.json"
        f.parent.mkdir(exist_ok=True)
        f.write_text("[]", encoding="utf-8")
        return {}
    n = len(c["ids"])
    found = where(c["h3"], c["area"], c["pop"], n, names)
    survey_areas(city, c, HERE / city / "web" / city, found)
    people = np.bincount(c["area"], c["pop"], n)
    ok = (people > 0) & np.isfinite(c["share"])
    weight = np.where(np.isfinite(c["fit_share"]), c["fit_weight"], 0)
    weight = weight / weight[ok].mean()
    out = {}
    for name, score in c["score"].items():
        los = np.bincount(c["area"], c["pop"] * score, n) / np.maximum(people, 1e-9)
        out[name] = [round(float(v), d) for a, b, w in zip(los[ok], c["share"][ok], weight[ok]) for v, d in ((a, 1), (b, 3), (w, 2))]
    out["where"] = [t for t, k in zip(found, ok) if k]
    out["census"] = census(city, c, n)[ok].reset_index(drop=True)
    return out


def main() -> None:
    """Write ``share_points.json`` and the survey areas."""
    with ProcessPoolExecutor(3) as ex:
        found = dict(zip(CITIES, ex.map(points, CITIES)))
    from transitlos.scoring.share_groups import groupings

    tables = {c: p.pop("census") for c, p in found.items() if p}
    t = pd.concat(tables.values(), keys=tables.keys(), names=["city"]).reset_index("city").reset_index(drop=True)
    by = [{**g, "of": {c: np.asarray(g["of"])[(t["city"] == c).to_numpy()].tolist() for c in tables}} for g in groupings(t.drop(columns=["city", "smod"]), t["smod"], t["city"], each=True)]
    keys = sorted({s for p in found.values() for s in p})
    text = json.dumps({**{s: {c: p[s] for c, p in found.items() if p.get(s)} for s in keys}, "by": by}, separators=(",", ":"), ensure_ascii=False)
    for folder in (HERE, *(HERE / c / "web" / c for c in CITIES)):
        (folder / FILE).write_text(text, encoding="utf-8")
    print({c: len(p.get("where", [])) for c, p in found.items()}, f"{len(text) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
