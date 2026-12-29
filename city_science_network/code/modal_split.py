"""Modal split per map area (UN metro, UN core, official metro, municipality) of every city-science city.

    python code/modal_split.py [city ...]

Writes `<city>/results/modal_split.json`. ``transit_share`` is transit / (transit + motorized); the other
shares are of all trips. Published units are only summed upwards, never split down.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "tools"))
from studytools.cache import pycensus_dir
from studytools.cache import resolve_cache_dir
from pycensus.transport.mode_groups import car_commuters

if TYPE_CHECKING:
    import geopandas as gpd
CENSUS = pycensus_dir(resolve_cache_dir())   # the shared study cache
AREAS = {"metro": "area_un_metro", "core": "area_un_core", "official": "area_official_metro", "municipality": "area_municipality"}
SOURCES = {"boston": "ACS 5-year (commuters by mode)", "san_francisco": "ACS 5-year (commuters by mode)", "toronto": "Statistics Canada, Census 2021 (commuters by main mode)",
          "concepcion": "INE Chile, Censo 2024 (commuters by mode)"}
def _published() -> dict:
    """Published shares of the municipality and of the rest of its region, per city in `PUBLISHED`."""
    from pycensus.transport.mobility.regions.taiwan import motc_mode_use

    c = str(HERE.parent / "cache")
    t = motc_mode_use.load(c)
    keys = ("transit_share", "car_share", "active_share")
    pick = lambda e: {k: e[k] for k in keys}  # noqa: E731
    return {"taipei": {"muni": pick(t["taipei_city"]), "rest": pick(t["new_taipei_city"]), "basis": t["taipei_city"]["basis"],
                       "source": t["taipei_city"]["source"] + "; New Taipei City 28.7 / 14.1 / 57.2 %"}}


PUBLISHED = ("taipei",)


AREA_FILES = {"metro": "un_metro.gpkg", "official": "metro_official.gpkg", "municipality": "municipality.gpkg", "core": "core.gpkg"}
UNITS = {   # finest unit with published commute modes
    "boston": ("results/census/blockgroup.parquet", ""), "san_francisco": ("results/census/blockgroup.parquet", ""),
    "concepcion": ("results/census/distrito.parquet", ""),   # sums of the published blocks
    "toronto": ("aoi_*/canada/dissemination-area/35.parquet", "statcan_"),
}
LOADED = {   # units read through a pycensus source: city -> (source label, census label, loader(aoi) -> GeoDataFrame with the four counts)
    "beerseba": ("CBS Israel, Census 2022 public-use file (main means of transport to work)", "sub-quarters / localities",
                 lambda aoi: __import__("pycensus.transport.mobility.regions.israel.cbs_commute", fromlist=["load"]).load(aoi=aoi, cache_dir=str(CENSUS))),
    "guadalajara": ("IMEPLAN, Encuesta Origen-Destino 2023 (main means of the first work trip, expanded)", "AGEBs of residence",
                    lambda aoi: __import__("pycensus.transport.mobility.regions.mexico.guadalajara.imeplan_eod", fromlist=["load"]).load(
                        aoi=aoi, cache_dir=str(CENSUS), data_dir=str(CENSUS / "mexico"))),
    "andorra": ("ENM 2050 citizen survey (CRES 2021): modes used the day before, by parish", "parishes", None),
}
MODE_COLS = ["publicTransportCommuters", "carCommuters", "walkCommuters", "bikeCommuters"]


def _area_union(city: str) -> gpd.GeoDataFrame:
    """Union of the city's analysis areas."""
    import geopandas as gpd

    gs = [gpd.read_file(HERE / city / f).to_crs(4326) for f in AREA_FILES.values() if (HERE / city / f).is_file()]
    return gpd.GeoDataFrame(geometry=[pd.concat(gs).union_all()], crs=4326)


def _andorra_units() -> gpd.GeoDataFrame:
    """Andorra parishes with commuters by mode from the ENM 2050 survey."""
    import geopandas as gpd

    from pycensus.transport.mobility.regions.andorra import enm_mobility

    t = enm_mobility.parish_table(str(CENSUS))
    g = gpd.read_parquet(HERE / "andorra" / "results" / "census" / "parish.parquet", columns=["GEOID", "geometry", "census_residents"])
    g = g.merge(t, on="GEOID")
    pop = pd.to_numeric(g["census_residents"], errors="coerce").fillna(0.0)
    for col, share in zip(MODE_COLS, ("transit_share", "car_share", "walk_share", "bike_share")):
        g[col] = pop * g[share]   # residents x share of respondents of the parish using the mode
    return g


def _units(city: str) -> gpd.GeoDataFrame:
    """Census units of a city with commuters by mode."""
    import glob

    import geopandas as gpd

    pat, pre = UNITS[city]
    files = sorted(glob.glob(str(HERE / city / pat))) or sorted(glob.glob(str(CENSUS / pat)))
    cols = [pre + c for c in MODE_COLS]
    parts = [gpd.read_parquet(f, columns=["GEOID", "geometry"] + cols) for f in files]
    u = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs).drop_duplicates("GEOID")
    return u.rename(columns=dict(zip(cols, MODE_COLS)))


def _from_cells(city: str) -> dict:
    """Shares per area from published units, each assigned whole by its representative point.

    Area share = transit commuters / commuters by car, transit, walking and cycling.
    """
    import geopandas as gpd
    import shapely

    if city in LOADED:
        u = (_andorra_units() if city == "andorra" else LOADED[city][2](_area_union(city))).to_crs(4326)
    else:
        u = _units(city).to_crs(4326)
    pts = u.geometry.representative_point()
    cols = ["publicTransportCommuters", "walkCommuters", "carCommuters", "bikeCommuters"]
    u["carCommuters"] = car_commuters(u, prefix="")   # all modes but transit, walking, cycling
    v = u[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    out = {}
    for area, f in AREA_FILES.items():
        p = HERE / city / f
        if not p.is_file():
            continue
        g = gpd.read_file(p).to_crs(4326).union_all()
        inside = shapely.contains_xy(g, pts.x.to_numpy(), pts.y.to_numpy())
        if not inside.any():
            continue
        s = v[inside].sum()
        tot = float(s.sum())
        if tot <= 0:
            continue
        out[area] = _finish({"transit_share": round(s["publicTransportCommuters"] / tot, 4), "walk_share": round(s["walkCommuters"] / tot, 4),
                     "car_share": round(s["carCommuters"] / tot, 4), "bike_share": round(s["bikeCommuters"] / tot, 4),
                     "basis": "residents' trips the day before (car, public transport, walking, cycling)" if city == "andorra" else "commuters (car, public transport, walking, cycling)",
                     "source": LOADED[city][0] if city in LOADED else SOURCES[city],
                     "level": f"{int(inside.sum()):,} " + (LOADED[city][1] if city in LOADED else f"census units ({UNITS[city][0].split('/')[-1].split('.')[0]})") + " by representative point"})
    return out


def _finish(e: dict) -> dict:
    """Add ``active_share`` and make ``transit_share`` transit / (transit + motorized).

    The share of all trips stays as ``transit_share_all``.
    """
    if "transit_share_all" not in e and e.get("car_share") is not None:
        e["transit_share_all"], tc = e["transit_share"], e["transit_share"] + e["car_share"]
        e["transit_share"] = round(e["transit_share"] / tc, 4) if tc > 0 else None
    if "active_share" not in e and e.get("walk_share") is not None:
        e["active_share"] = round(e["walk_share"] + (e.get("bike_share") or 0.0), 4)
    return e


def _mixed(city: str, muni: dict, rest: dict, basis: str, source: str, only: tuple[str, ...] | None = None) -> dict:
    """Population-weighted mix per area of the municipality's and the rest of the region's shares."""
    f = HERE / city / "results" / "downloads" / "h3_res9.parquet"
    d = pd.read_parquet(f)
    pop = pd.to_numeric(d.get("census_residents", d.get("population")), errors="coerce").fillna(0.0)
    inm = d["area_municipality"].fillna(False).astype(bool)
    out = {}
    for area, flag in AREAS.items():
        if only and area not in only:
            continue
        m = d[flag].fillna(False).astype(bool) if flag in d.columns else None
        if m is None or not m.any():
            continue
        p_in, p_out = float(pop[m & inm].sum()), float(pop[m & ~inm].sum())
        if p_in + p_out <= 0:
            continue
        e = {k: round((p_in * muni[k] + p_out * rest[k]) / (p_in + p_out), 4) for k in muni if k in rest and muni[k] is not None and rest[k] is not None}
        e.update({"basis": basis, "source": source,
                  "level": "municipality" if area == "municipality" else f"mix: {100 * p_in / (p_in + p_out):.0f}% of residents in the municipality, the rest at the region's value"})
        out[area] = _finish(e)
    return out


def _hamburg() -> dict:
    """Area shares from MiD 2023 (Bezirke) and MiD 2017 (surrounding Kreise).

    Each cell takes its unit's shares; an area is the population-weighted mean of its cells.
    """
    import geopandas as gpd
    import h3
    import numpy as np

    from pycensus.transport.mobility.regions.germany.hamburg import mid

    c = str(HERE.parent / "cache")
    d = pd.read_parquet(HERE / "hamburg" / "results" / "downloads" / "h3_res9.parquet")
    pop = pd.to_numeric(d.get("census_residents", d.get("population")), errors="coerce").fillna(0.0).to_numpy()
    ll = np.array([h3.cell_to_latlng(x) for x in d["h3_cell"]])
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(ll[:, 1], ll[:, 0]), crs=4326)
    cols = {"transit_share": "transit_trip_share", "car_share": "car_trip_share", "walk_share": "walk_trip_share", "bike_share": "bike_trip_share"}
    vals = {k: np.full(len(d), np.nan) for k in cols}
    for units, year in ((mid.kreise(c), 2017), (mid.bezirke(c), 2023)):   # Bezirke last: they win inside Hamburg
        u = units.to_crs(4326)
        j = gpd.sjoin(pts, u[list(cols.values()) + ["geometry"]], how="left", predicate="within").groupby(level=0).first()
        for k, col in cols.items():
            v = j[col].reindex(range(len(d))).to_numpy(float)
            vals[k] = np.where(np.isfinite(v), v, vals[k])
    out = {}
    for area, flag in AREAS.items():
        m = d[flag].fillna(False).astype(bool).to_numpy() if flag in d.columns else None
        if m is None or not m.any():
            continue
        ok = m & np.isfinite(vals["transit_share"]) & (pop > 0)
        if pop[ok].sum() <= 0:
            continue
        e = {k: round(float(np.average(vals[k][ok], weights=pop[ok])), 4) for k in cols}
        e.update({"basis": "residents' trips by main mode", "source": "MiD 2023 (Bezirke of Hamburg, city modal-split WFS) and MiD 2017 regional report (Kreise around the city)",
                  "level": f"population-weighted over the published units ({100 * pop[ok].sum() / pop[m].sum():.0f}% of the area's residents covered)"})
        out[area] = _finish(e)
    return out


def _gipuzkoa() -> dict:
    """Area shares of Donostia and Gipuzkoa from INE ECEPOV-2021."""
    from pycensus.transport.mobility.regions.spain import ecepov

    cache = str(HERE.parent / "cache")
    find = lambda entries, name: next((e for k, e in entries.items() if name in k), None)  # noqa: E731
    src = "INE ECEPOV-2021 (persons 16+, main means of transport to work or study)"
    shares = lambda e: {"transit_share": e["transit_share"], "walk_share": e["walk_share"], "car_share": e["car_share"]}  # noqa: E731
    pick = lambda e, lvl: _finish({**shares(e), "basis": "trips to work or study (walking; cycling is in 'other')", "source": src, "level": lvl})  # noqa: E731
    out = {}
    don, prov = find(ecepov.municipalities(cache), "Donostia"), find(ecepov.provinces(cache), "Gipuzkoa")
    if don and prov:   # UN metro and core: Donostia mixed with the province minus Donostia
        tot = max(prov["total"] - don["total"], 1)
        rest = {"transit_share": (prov["public"] - don["public"]) / tot, "car_share": (prov["private"] - don["private"]) / tot, "walk_share": (prov["walk"] - don["walk"]) / tot}
        out.update(_mixed("gipuzkoa", shares(don), rest, "trips to work or study (walking; cycling is in 'other')", src + ": Donostia, and the rest of Gipuzkoa (province minus Donostia)",
                          only=("metro", "core")))
    if don:
        out["municipality"] = pick(don, "Donostia / San Sebastián")
    if prov:
        out["official"] = pick(prov, "province of Gipuzkoa")
    return out


def _shanghai() -> dict:
    """Central-city commuting share (2019, inside the outer ring, about 662 km2), stored under ``central_city``.

    No map area has a published share. Walking and cycling are not published: Taipei's part is used (approximate).
    """
    from pycensus.transport.mobility.regions.china.shanghai import transport_survey

    f = transport_survey.load(str(HERE.parent / "cache"))["central_city_commute"]
    o = pd.read_parquet(HERE / "taipei" / "results" / "outcomes.parquet", columns=["active_share", "n_sample"])
    active = float(np.average(o["active_share"], weights=o["n_sample"]))
    return {"central_city": {"transit_share": round(f["transit_share"] / (1 - active), 4), "transit_share_all": f["transit_share"], "approximate": True, "basis": f["basis"] + "; walking and cycling left out as in Taipei",
                     "source": f["source"], "level": f["territory"]}}


def build(city: str) -> Path | None:
    """Write `<city>/results/modal_split.json`; None when there is no data."""
    if city in SOURCES or city in LOADED:
        data = _from_cells(city)
    elif city == "gipuzkoa":
        data = _gipuzkoa()
    elif city == "hamburg":
        data = _hamburg()
    elif city == "shanghai":
        data = _shanghai()
    elif city in PUBLISHED:
        c = _published()[city]
        data = _mixed(city, c["muni"], c["rest"], c["basis"], c["source"])
    else:
        data = {}
    if not data:
        return None
    p = HERE / city / "results" / "modal_split.json"
    p.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    print(city, {a: float(v["transit_share"]) for a, v in data.items()})
    return p


if __name__ == "__main__":
    cities = sys.argv[1:] or ["andorra", "beerseba", "boston", "concepcion", "guadalajara", "hamburg", "shanghai", "taipei", "toronto", "san_francisco", "gipuzkoa"]
    for c in cities:
        build(c)
