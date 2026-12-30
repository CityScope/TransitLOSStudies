"""Observed transit use per city on the finest published unit (the outcome table of the study).

    python scoring/outcomes.py [city ...]          # <city>/results/outcomes.parquet

``transit_share`` 0-1; ``n`` commuters or trips; ``n_sample`` people surveyed; ``basis`` (see BASIS); ``level``; ``source``.
``share_tc`` = transit / (transit + motorized), with ``n_tc``, ``n_sample_tc``: used by the fits and maps.
``walk_share``, ``active_share``, ``motorized_part``: parts of all trips, maps only. ``year``: survey year (the middle one of a multi-year survey)."""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "tools"))
from studytools.cache import pycensus_dir, resolve_cache_dir  # noqa: E402
from pycensus.transport.mode_groups import car_commuters  # noqa: E402
CENSUS = pycensus_dir(resolve_cache_dir())   # shared study cache
CACHE = str(CENSUS)
FOUR = ["publicTransportCommuters", "carCommuters", "walkCommuters", "bikeCommuters"]
BASIS = {"commuters": "workers by usual main mode to work, by residence",
         "work_trips": "surveyed workers by main mode of their first work trip of the day, by residence",
         "trips_origin": "weekday trips of every purpose by mode, by the unit the trip starts in",
         "trips_residence": "residents' trips of every purpose by main mode, by residence",
         "vehicle_uses_commute": "vehicles used on residents' commuting / school trips (every vehicle of a trip counted), by residence",
         "respondents_day_before": "respondents' modes used the day before x residents, by residence"}


def _aoi(city: str) -> gpd.GeoDataFrame:
    """The city's area of interest in WGS84."""
    return gpd.read_file(HERE / city / "aoi.gpkg").to_crs(4326)


def _commuters(g: gpd.GeoDataFrame, prefix: str = "", sample: object = None) -> gpd.GeoDataFrame:
    """Outcome table from commuter counts by mode.

    Args:
        g: Units with GEOID and the ``FOUR`` columns.
        prefix: Prefix of those columns.
        sample: People surveyed per unit; defaults to the commuters.

    Returns:
        Units with commuters.
    """
    v = g[[prefix + c for c in FOUR]].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy()
    n = v.sum(1)
    out = gpd.GeoDataFrame({"GEOID": g["GEOID"].astype(str).to_numpy(), "transit_share": np.where(n > 0, v[:, 0] / np.maximum(n, 1e-9), np.nan),
                            "n": n, "n_sample": n if sample is None else sample}, geometry=g.geometry.to_numpy(), crs=g.crs)
    car = car_commuters(g.rename(columns={prefix + c: c for c in FOUR}) if prefix else g, prefix="")   # neither transit, walking nor cycling
    out = _tc(out, v[:, 0] / np.maximum(n, 1e-9), np.nan_to_num(car) / np.maximum(n, 1e-9))
    allm = np.maximum(v[:, 0] + np.nan_to_num(car) + v[:, 2] + v[:, 3], 1e-9)
    if "name" in g:
        out["name"] = g["name"].astype(str).to_numpy()
    return _active(out, v[:, 2] / allm, (v[:, 2] + v[:, 3]) / allm)[out["n"].to_numpy() > 0]


def _active(out: gpd.GeoDataFrame, walk: object, active: object) -> gpd.GeoDataFrame:
    """Add walk_share, active_share and motorized_part (shares of all trips).

    Args:
        out: Outcome table.
        walk: Walking share; None when only walking plus cycling is known.
        active: Walking plus cycling share.

    Returns:
        The table.
    """
    out["walk_share"] = np.nan if walk is None else np.asarray(walk, float)
    out["active_share"] = np.asarray(active, float)
    out["motorized_part"] = 1.0 - out["active_share"]
    return out


def _tc(out: gpd.GeoDataFrame, transit: object, car: object) -> gpd.GeoDataFrame:
    """Add share_tc = transit / (transit + car) and the counts behind it.

    Args:
        out: Outcome table with n and n_sample.
        transit: Transit share.
        car: Motorized non-transit share.

    Returns:
        The table.
    """
    t, c = np.asarray(transit, float), np.asarray(car, float)
    tc = t + c
    out["share_tc"] = np.where(tc > 0, t / np.where(tc > 0, tc, 1.0), np.nan)
    out["n_tc"] = pd.to_numeric(out["n"], errors="coerce").to_numpy(float) * tc
    out["n_sample_tc"] = pd.to_numeric(out["n_sample"], errors="coerce").to_numpy(float) * tc
    return out


def acs(city: str) -> tuple:
    """US block groups (table, level, basis, source)."""
    g = gpd.read_parquet(HERE / city / "results" / "census" / "blockgroup.parquet")
    return _commuters(g), "block group", "commuters", "ACS 5-year"


def toronto(city: str) -> tuple:
    """Toronto dissemination areas."""
    import glob

    parts = [gpd.read_parquet(f) for f in sorted(glob.glob(str(CENSUS / "aoi_*" / "canada" / "dissemination-area" / "35.parquet")))]
    g = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs).drop_duplicates("GEOID")
    g = g[g.intersects(_aoi(city).to_crs(g.crs).union_all())]
    return _commuters(g, "statcan_"), "dissemination area", "commuters", "Statistics Canada, Census 2021"


def concepcion(city: str) -> tuple:
    """Concepcion census blocks."""
    from pycensus.clients.ine_chile.ine import manzana

    g = manzana.load(aoi=_aoi(city), data_dir=str(CENSUS / "chile"))
    return _commuters(g), "block (manzana) / rural entity", "commuters", "INE Chile, Censo 2024"


def beerseba(city: str) -> tuple:
    """Beersheba sub-quarters and localities."""
    from pycensus.transport.mobility.regions.israel import cbs_commute

    g = cbs_commute.load(aoi=_aoi(city), cache_dir=CACHE)
    g["name"] = [" ".join(w.capitalize() for w in n.split()) for n in g["name"].astype(str)]
    return _commuters(g), "sub-quarter / locality", "commuters", "CBS Israel, Census 2022 public-use file"


def guadalajara(city: str) -> tuple:
    """Guadalajara survey centralidades."""
    from pycensus.transport.mobility.regions.mexico.guadalajara import imeplan_eod

    # coarsest zones: finer ones have ~16 surveyed commuters each, too noisy
    g = imeplan_eod.load(aoi=_aoi(city), level="centralidad", cache_dir=CACHE, data_dir=str(CENSUS / "mexico"))
    return (_commuters(g, sample=pd.to_numeric(g["imepeod_sampleCommuters"], errors="coerce").to_numpy()), "centralidad of residence", "work_trips",
            "IMEPLAN, Encuesta Origen-Destino 2023")


def gipuzkoa(city: str) -> tuple:
    """Donostia neighbourhoods and the comarcas of the Basque study."""
    from pycensus.transport.mobility.regions.spain.euskadi import donostia_pmus, em_capv

    b = donostia_pmus.load(cache_dir=CACHE)
    nb = b["donpmus_tripsTotal"].astype(float)
    z = em_capv.load(aoi=_aoi(city), cache_dir=CACHE)
    z = z[z["GEOID"] != "20-CAP"]                     # the city comes from its neighbourhoods
    nz = z["emcapv_tripsTotal"].astype(float)
    out = gpd.GeoDataFrame({"GEOID": [*("auzoa-" + b["GEOID"]), *("zone-" + z["GEOID"])],
                            "transit_share": [*(b["donpmus_publicTransportTrips"] / nb), *(z["emcapv_publicTransportTrips"] / nz)],
                            "n": [*nb, *nz], "n_sample": np.nan,
                            "name": [*b["name"], *z["zone"]],
                            "unit": [*(["neighbourhood"] * len(b)), *(["comarca"] * len(z))]},
                           geometry=[*b.geometry.to_crs(4326), *z.geometry.to_crs(4326)], crs=4326)
    car = [*((b["donpmus_carTrips"] + b["donpmus_motorcycleTrips"]) / nb), *((z["emcapv_carTrips"] + z["emcapv_motorcycleTrips"]) / nz)]
    out = _tc(out, out["transit_share"], car)
    walk = [*(b["donpmus_walkTrips"] / nb), *(z["emcapv_walkTrips"] / nz)]
    out = _active(out, walk, np.add(walk, [*(b["donpmus_bikeTrips"] / nb), *(z["emcapv_bikeTrips"] / nz)]))
    return (out, "neighbourhood of Donostia (15) / comarca of the Basque mobility study", "trips_origin",
            "PMUS San Sebastian 2024-2029 (EM CAPV 2021 + 2022 oversample); Estudio de la Movilidad de la CAPV 2021")


def taipei(city: str) -> tuple:
    """Taipei districts (2018) and New Taipei zones (2010), vehicles used on commutes."""
    from pycensus.transport.mobility.regions.taiwan.greater_taipei import shuangbei_commute
    from pycensus.transport.mobility.regions.taiwan.taipei import mode_use as taipei_mode_use

    g = taipei_mode_use.load(cache_dir=CACHE, data_dir=str(CENSUS / "taiwan"))
    z = shuangbei_commute.load(cache_dir=CACHE, data_dir=str(CENSUS / "taiwan"))
    z = z[z["county"] == "New Taipei City"]
    out = gpd.GeoDataFrame({"GEOID": [*("district-" + g["GEOID"]), *("zone-" + z["GEOID"])],
                            "transit_share": [*g["transit_commute_share"], *z["transit_commute_share"]], "n": np.nan,
                            "n_sample": [*g["sample_out_yesterday"], *z["sample_trips"]],
                            "name": [*([""] * len(g)), *z["zone"]],
                            "year": [*([2018] * len(g)), *([2010] * len(z))]},
                           geometry=[*g.geometry, *z.geometry], crs=4326)
    out = _tc(out, out["transit_share"], [*g["private_motorised_commute_share"], *z["private_motorised_commute_share"]])
    out = _active(out, None, [*g["nonmotorised_commute_share"], *z["nonmotorised_commute_share"]])
    return (out, "district of Taipei City (12) / traffic zone of New Taipei (7)", "vehicle_uses_commute",
            "Taipei DOT daily mode-use survey 2018; MOTC daily mode-use survey 2010 (Taipei DOT report 102-03)")


def hamburg(city: str) -> tuple:
    """Hamburg Bezirke (MiD 2023) and Metropolregion Kreise (MiD 2017)."""
    from pycensus.transport.mobility.regions.germany.hamburg import mid as mid_hamburg

    b = mid_hamburg.bezirke(cache_dir=CACHE)
    k = mid_hamburg.kreise(data_dir=str(CENSUS / "germany"))
    out = gpd.GeoDataFrame({"GEOID": [*("bezirk-" + b["GEOID"]), *("kreis-" + k["GEOID"])],
                            "transit_share": [*b["transit_trip_share"], *k["transit_trip_share"]], "n": np.nan, "n_sample": np.nan,
                            "name": [*b["name"], *k["name"]],
                            "year": [*([2023] * len(b)), *([2017] * len(k))]},
                           geometry=[*b.geometry.to_crs(4326), *k.geometry.to_crs(4326)], crs=4326)
    out = _tc(out, out["transit_share"], [*b["car_trip_share"], *k["car_trip_share"]])
    walk = [*b["walk_trip_share"], *k["walk_trip_share"]]
    out = _active(out, walk, np.add(walk, [*b["bike_trip_share"], *k["bike_trip_share"]]))
    return out, "Bezirk of Hamburg (7) / Kreis of the Metropolregion (13)", "trips_residence", "MiD 2023 Hamburg; MiD 2017 Metropolregion Hamburg regional report"


def andorra(city: str) -> tuple:
    """Andorra parishes."""
    sys.path.insert(0, str(HERE / "code"))
    import modal_split

    return _commuters(modal_split._andorra_units().rename(columns={"parish": "name"}), sample=np.nan), "parish", "respondents_day_before", "ENM 2050 citizen survey (CRES 2021)"


CITIES = {"boston": acs, "san_francisco": acs, "toronto": toronto, "concepcion": concepcion, "beerseba": beerseba, "guadalajara": guadalajara,
          "gipuzkoa": gipuzkoa, "taipei": taipei, "hamburg": hamburg, "andorra": andorra}
YEARS = {"boston": 2022, "san_francisco": 2022, "toronto": 2021, "concepcion": 2024, "beerseba": 2022, "guadalajara": 2023, "gipuzkoa": 2021, "andorra": 2021}      # ACS 2020-2024
# shanghai: no mode split below the city is published


def build(city: str) -> gpd.GeoDataFrame:
    """Write and return ``<city>/results/outcomes.parquet``."""
    g, level, basis, source = CITIES[city](city)
    g = g.to_crs(4326).assign(city=city, level=level, basis=basis, basis_text=BASIS[basis], source=source)
    if "year" not in g:
        g["year"] = YEARS[city]
    g.to_parquet(HERE / city / "results" / "outcomes.parquet")
    return g


def main() -> None:
    """Build the tables of the cities and print a summary."""
    for c in sys.argv[1:] or list(CITIES):
        try:
            t = build(c)
            w = t["n"].fillna(1.0)
            print(f"{c:14s} {len(t):6d} {t['level'].iloc[0]:32s} {t['basis'].iloc[0]:22s} transit share {np.average(t['transit_share'], weights=w):.3f}"
                  f"  sample {t['n_sample'].sum():,.0f}", flush=True)
        except Exception as exc:
            print(f"{c:14s} FAILED: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
