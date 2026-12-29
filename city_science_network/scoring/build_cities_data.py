"""Neighbourhoods of the cities for the score fit (``cities_fit.py``).

    python scoring/build_cities_data.py [folder]     # data/cities_fit/areas.parquet, areas.npz

Cities outside Spain only; a city with only coarse units (Hamburg) is left out."""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from transitlos.fit import cities_data

HERE = Path(__file__).resolve().parents[1]
CITIES = ("boston", "san_francisco", "toronto", "concepcion", "guadalajara", "beerseba", "taipei")
COARSE = ("guadalajara", "taipei")        # nothing finer exists
SERVED = {"guadalajara": 5}               # drop survey zones without formal services in the feed

GROUP = {"concepcion": 1, "guadalajara": 1}      # Latin America: own wealth and education effects
# extra controls from census tables: control -> (table, column, log); never car ownership
MORE = {"guadalajara": {"schooling_years": ("ageb", "inegi_educationMeanGrade", False)},
        "concepcion": {"schooling_years": ("manzana", "ine_cl_meanSchoolingYears", False)}, "beerseba": {"median_wage": ("statistical_area", "cbs_employeesMedianAnnualWage", True)}}


def from_census(name: str, areas: gpd.GeoDataFrame, table: str, column: str, log: bool) -> np.ndarray:
    """People-weighted mean of a census column over the census areas centred in each unit.

    Args:
        name: City folder name.
        areas: The units.
        table: Census table name.
        column: Census column.
        log: Average the natural logarithm.

    Returns:
        One value per unit, NaN without data.
    """
    t = gpd.read_parquet(HERE / name / "results" / "census" / f"{table}.parquet", columns=[column, "population", "geometry"])
    t = t.set_geometry(t.representative_point()).to_crs(areas.crs)
    v, w = (pd.to_numeric(t[c], errors="coerce").to_numpy(float) for c in (column, "population"))
    v = np.log(np.where(v > 0, v, np.nan)) if log else v
    ok = np.isfinite(v) & (w > 0)
    j = gpd.sjoin(t.loc[ok, ["geometry"]].assign(v=v[ok] * w[ok], w=w[ok]), areas.reset_index(drop=True)[["geometry"]], predicate="within").groupby("index_right")[["v", "w"]].sum()
    return (j["v"] / j["w"]).reindex(range(len(areas))).to_numpy()


def city(name: str) -> tuple:
    """Fit data of one city (``transitlos.fit.cities_data.part``)."""
    f = HERE / name / "scoring" / "fit"
    u = pd.read_parquet(f / "units.parquet")
    g = gpd.read_parquet(HERE / name / "results" / "outcomes.parquet")
    g = g[np.isfinite(g["share_tc"])]      # the units of studytools.fit_data, in its order
    p = g.geometry.to_crs(3857).centroid.to_crs(4326)
    u["lon"], u["lat"] = p.x.to_numpy(), p.y.to_numpy()
    u[cities_data.GROUP] = GROUP.get(name, 0)
    for k, how in MORE.get(name, {}).items():
        u[k] = from_census(name, g, *how)
    u["n"] = pd.to_numeric(u["n"], errors="coerce").fillna(np.minimum(u["weight"], 5000))
    u["w"] = np.where(np.isfinite(u["weight"]) & (u["weight"] > 0), u["weight"], u["pop"])
    u["use"] = (u["cells"] > 0) & np.isfinite(u["share"]) & (u["n"] > 0) & (u["resolution"] >= (1 if name in COARSE else 2)) & (u["los_default"] >= SERVED.get(name, -1))
    areas = u["GEOID"].astype(str).to_numpy()
    if (f / "areas.parquet").exists():
        areas = pd.read_parquet(f / "areas.parquet").drop_duplicates("GEOID").set_index("GEOID").reindex(u["GEOID"].astype(str))["area"].to_numpy()
    return cities_data.part(u, np.load(f / "items.npz"), areas)


def main() -> None:
    """Write the data of every city."""
    parts = {}
    for c in CITIES:
        parts[c] = city(c)
        print(c, len(parts[c][0]), "neighbourhoods, mean share", round(float(np.average(parts[c][0]["share"], weights=parts[c][0]["n"])), 3), flush=True)
    cities_data.write(parts, Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data" / "cities_fit")


if __name__ == "__main__":
    main()
