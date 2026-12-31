"""Fit data of a place (city, province) for the score fits.

    python -m studytools.fit_data [place ...]      # from the study folder; default: every place with an outcome table

Reads `<place>/results/outcomes.parquet`, `results/downloads/h3_res11.parquet` and `<place>/scoring/`. Writes `<place>/scoring/fit/`:
    units.parquet   per outcome unit: GEOID, y / n (transit; transit + car), weight (people), fold (res-7 parent), controls, population, cells, los_default
    items.npz       it_cell, it_mode (0 bus, 1 tram, 2 rail), it_h (min), it_v (km/h, clipped per mode), it_d (m, streets), cell_unit, cell_pop
Items of one mode with equal headway and speed are kept only at the nearest station. Tram and rail stations opened after the survey year of a unit (`year`) do not count for it.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterable

import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl

HERE = Path(os.environ.get("STUDY_ROOT") or Path.cwd())   # folder of the places: <place>/results, <place>/scoring
RESULTS = os.environ.get("STUDY_RESULTS", "results")   # census tables inside a place: "results" or "results/metro"
STATIONS = os.environ.get("STUDY_STATIONS")   # folder of a national station table; else <place>/scoring/stop_profiles.parquet
CELL_RES, FOLD_RES, N_FOLDS = 11, 7, 5
# control -> (candidate columns of the res-11 table, transform); car ownership is left out, it is an outcome of the service
CONTROLS = {
    "log_income": (["medianHouseholdIncome"], "log"),
    "poverty_share": (["poverty_share"], ""),
    "university_share": (["university_share"], ""),
    "basic_education_share": (["education_basic_or_less_share"], ""),
    "unemployment_rate": (["unemployment_rate"], ""),
    "under18_share": (["under18_share"], ""),
    "over65_share": (["over65_share"], ""),
    "single_person_share": (["singlePersonHouseholds/households"], ""),
    "renter_share": (["renter_households_share", "acs_renter_rate", "statcan_renter_rate", "renter_rate", "cbs_renter_rate"], ""),
    "foreign_born_share": (["foreign_born_share"], ""),
    "log_density_1km": (["population_per_km2_buffer_1km"], "log1p"),
    "left_share": (["elec_national_left_share"], ""),
    "old_housing_share": (["dwellings_built_before_1945_share"], ""),
}
if os.environ.get("FIT_EXTRA_DENSITY"):   # extra density buffers to compare: units get log_density_<buffer>
    for _b in ("500m", "2km", "3km", "4km", "5km"):
        CONTROLS[f"log_density_{_b}"] = ([f"population_per_km2_buffer_{_b}"], "log1p")
POP = ("census_residents", "population")


def _cells(city: str) -> pd.DataFrame:
    """Populated res-11 cells with their population and the raw control columns."""
    import pyarrow.parquet as pq

    f = HERE / city / RESULTS / "downloads" / "h3_res11.parquet"
    names = set(pq.read_schema(f).names)
    pop = next(c for c in POP if c in names)
    want = {pop}
    for cands, _ in CONTROLS.values():
        for c in cands:
            want.update(c.split("/"))
    extra = {"pop_workplaces_total", "workplaces", "population_per_km2_buffer_1km", "worldpop_population_per_km2_buffer_1km"} & names
    t = pd.read_parquet(f, columns=["h3_cell", *sorted((want | extra) & names)]).drop_duplicates("h3_cell")
    t = t.rename(columns={pop: "pop"})
    t["pop"] = pd.to_numeric(t["pop"], errors="coerce").fillna(0.0)
    t = t[t["pop"] > 0].reset_index(drop=True)
    out = pd.DataFrame({"h3": t["h3_cell"].astype(str), "pop": t["pop"].astype(float)})
    for name, (cands, tr) in CONTROLS.items():
        src = next((c for c in cands if all(p in t.columns for p in c.split("/"))), None)
        if src is None:
            continue
        if "/" in src:
            a, b = src.split("/")
            v = pd.to_numeric(t[a], errors="coerce") / pd.to_numeric(t[b], errors="coerce").where(lambda s: s > 0)
        else:
            v = pd.to_numeric(t[src], errors="coerce")
        if tr == "log":
            v = np.log(v.where(v > 0))
        elif tr == "log1p":
            v = np.log1p(v.clip(lower=0))
        out[name] = v.astype(float)
    out["log_density_1km"] = np.log1p(_density_1km(t, out["h3"]).clip(lower=0))
    return out


def _density_1km(t: pd.DataFrame, h3_cells: pd.Series) -> pd.Series:
    """Density control per cell: people + workplaces per km2 in the res-9 disk of 3 steps (3.9 km2), else census, else WorldPop, people in 1 km."""
    import h3

    if "pop_workplaces_total" in t.columns and "workplaces" in t.columns and float(pd.to_numeric(t["workplaces"], errors="coerce").fillna(0).sum()) > 0:
        par = np.array([h3.cell_to_parent(c, 9) for c in t["h3_cell"].astype(str)])
        tot = pd.to_numeric(t["pop_workplaces_total"], errors="coerce").fillna(0.0).groupby(par).sum()
        d = tot.to_dict()
        area = h3.average_hexagon_area(9, "km^2")
        cache = {}

        def dens(p: str) -> float:
            """Density of the disk around a res-9 cell."""
            if p not in cache:
                ring = h3.grid_disk(p, 3)
                cache[p] = sum(d.get(q, 0.0) for q in ring) / (len(ring) * area)
            return cache[p]

        pr = np.array([h3.cell_to_parent(c, 9) for c in h3_cells.astype(str)])
        return pd.Series([dens(p) for p in pr], index=h3_cells.index)
    for col in ("population_per_km2_buffer_1km", "worldpop_population_per_km2_buffer_1km"):
        if col in t.columns:
            v = pd.to_numeric(t[col], errors="coerce")
            if v.notna().any():
                return v.reset_index(drop=True).set_axis(h3_cells.index)
    return pd.Series(np.nan, index=h3_cells.index)


def _utm(g: gpd.GeoDataFrame) -> str:
    """UTM zone of the area's centre (units of the outer region can span two zones, where geopandas' estimate gives up)."""
    b = g.to_crs(4326).total_bounds
    lon, lat = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return "EPSG:%d" % ((32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1)


def items(city: str, cell_h3: Iterable[int], years: np.ndarray | None = None, pbf: Path | None = None) -> pl.DataFrame:
    """Service items of the given cells (see the module docstring; ``transitlos.fit.survey_year.items_at``).

    Args:
        city: City folder name.
        cell_h3: The cells.
        years: Survey year of each cell, 0 unknown; None: today's stations.
        pbf: OpenStreetMap extract with the dates of the stations; None: see ``pygeofeatures.osm.load_features``.

    Returns:
        ``cell``, ``mode``, ``h``, ``v``, ``d``.
    """
    from transitlos.access.items import SPEED_CLIP, profile_table
    from transitlos.fit.survey_year import items_at, station_openings

    from .cache import resolve_cache_dir

    src = HERE / city / "scoring"
    if STATIONS:
        from transitlos.access import station_table

        _, prof = station_table.load(STATIONS)
        arrays, openings = (prof.mode, prof.h, prof.v), None
    else:
        st = pl.read_parquet(src / "stop_profiles.parquet")
        arrays = [st.select(pl.col(f"^{c}_\\d+$")).to_numpy() for c in ("mode", "h", "v")]
        openings = None if years is None else station_openings(st["lat"], st["lon"], arrays[0], pbf=pbf, cache_dir=resolve_cache_dir() / "wikidata")
    years = np.zeros(len(cell_h3), int) if years is None else years
    return items_at(profile_table(*arrays), openings, pl.scan_parquet(src / "cell_stops.parquet"), list(cell_h3), years, speed_clip=SPEED_CLIP)


def build(city: str, pbf: Path | None = None) -> dict:
    """Writes `<city>/scoring/fit/` (see the module docstring).

    Args:
        city: City folder name.
        pbf: OpenStreetMap extract of the place (opening dates of the stations).

    Returns:
        Counts of the build.
    """
    import geopandas as gpd
    import h3
    from transitlos.access.items import assign_units

    units = gpd.read_parquet(HERE / city / "results" / "outcomes.parquet").to_crs(4326).reset_index(drop=True)
    units = units[np.isfinite(units["share_tc"])].reset_index(drop=True)
    if units.empty:   # a place with no outcome unit (a province none of the surveys covers): nothing to fit
        print({"city": city, "units": 0}, flush=True)
        return {"city": city, "units": 0}
    cells = _cells(city)
    cells["unit"] = assign_units(cells["h3"], units)
    cells = cells[cells["unit"] >= 0].reset_index(drop=True)
    from transitlos.fit.survey_year import survey_years

    years = survey_years(units["year"])[cells["unit"]] if "year" in units else None
    it = items(city, cells["h3"], years, pbf)
    out = HERE / city / "scoring" / "fit"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "items.npz", it_cell=it["cell"].to_numpy(), it_mode=it["mode"].to_numpy().astype(np.int8),
                        it_h=it["h"].to_numpy(), it_v=it["v"].to_numpy(), it_d=it["d"].to_numpy(),
                        cell_unit=cells["unit"].to_numpy(np.int32), cell_pop=cells["pop"].to_numpy(np.float32))
    # unit table: outcome counts, people represented, spatial fold, controls (population-weighted means over the unit's cells)
    share = units["share_tc"].to_numpy(float)
    seen = np.isfinite(share)   # a unit without an observed share has no counted people
    n_s = pd.to_numeric(units["n_sample_tc"], errors="coerce").to_numpy(float)
    n_e = pd.to_numeric(units["n_tc"], errors="coerce").to_numpy(float)
    n_lik = np.where(np.isfinite(n_s) & (n_s > 0), n_s, n_e)          # the people actually counted / surveyed
    n_lik = np.where(seen, n_lik, 0.0)
    pop_u = np.bincount(cells["unit"], weights=cells["pop"], minlength=len(units))
    weight = np.where(np.isfinite(n_e) & (n_e > 0), n_e, pop_u)           # the people a unit stands for
    cen = units.geometry.to_crs(_utm(units)).centroid.to_crs(4326)
    parent = [h3.latlng_to_cell(p.y, p.x, FOLD_RES) for p in cen]
    rng = np.random.default_rng(7)
    up = sorted(set(parent))
    fold_of = dict(zip(up, rng.integers(0, N_FOLDS, len(up))))
    tab = pd.DataFrame({"GEOID": units["GEOID"].astype(str), "share": share, "n": n_lik, "y": np.where(seen, share, 0.0) * n_lik, "weight": weight,
                        "pop": pop_u, "cells": np.bincount(cells["unit"], minlength=len(units)), "fold": [int(fold_of[p]) for p in parent],
                        "basis": units["basis"].astype(str)})
    wpop = cells["pop"].to_numpy(float)
    # default map score per unit, population-weighted over its cells (0 where no stop is reached)
    sc = pd.read_parquet(HERE / city / "scoring" / "scores_default.parquet")
    los = pd.Series(sc["los"].to_numpy(float), index=sc["h3"].astype(str)).reindex(cells["h3"]).fillna(0.0).to_numpy()
    tab["los_default"] = np.bincount(cells["unit"], weights=los * wpop, minlength=len(units)) / np.maximum(pop_u, 1e-9)
    for name in CONTROLS:
        if name not in cells.columns:
            continue
        v = cells[name].to_numpy(float)
        ok = np.isfinite(v)
        num = np.bincount(cells["unit"][ok], weights=(v * wpop)[ok], minlength=len(units))
        den = np.bincount(cells["unit"][ok], weights=wpop[ok], minlength=len(units))
        tab[name] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    try:   # resolution of each outcome unit: the fits' curves use only high-resolution units
        from pycensus.land import urbanization

        tab["resolution"] = urbanization.polygon_resolution(units).astype(np.int8)
    except Exception as exc:  # noqa: BLE001 - without the 1 km grid the units are not labelled
        print(f"[fit data] resolution not computed ({exc})", flush=True)
    tab.to_parquet(out / "units.parquet")
    res = {"city": city, "units": len(tab), "units_with_cells": int((tab["cells"] > 0).sum()), "cells": len(cells),
           "items": len(it), "controls": [c for c in CONTROLS if c in tab.columns]}
    print(res, flush=True)
    return res


if __name__ == "__main__":
    cities = sys.argv[1:] or sorted(p.parents[1].name for p in HERE.glob("*/results/outcomes.parquet"))
    for c in cities:
        build(c)
