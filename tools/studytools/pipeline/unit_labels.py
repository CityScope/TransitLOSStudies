"""Resolution label (0 very low ... 3 high) of the native units without polygons in the maps' census levels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
import polars as pl


def _checkpoints(study: Path, city: str) -> Path:
    return study / city / "results" / "map_inputs_checkpoint"


def _us_precincts(city: str, cache: Path, states: list) -> gpd.GeoDataFrame:
    """City precincts, and the NYT 2024 precincts outside them."""
    from pycensus.society.elections.regions.usa.precincts import nyt2024
    from pycensus.society.elections.regions.usa.precincts.loader import _precinct_geometry, _raw

    own = _precinct_geometry(city, _raw(str(cache)))[["geometry"]]
    foot = own.union_all()
    parts = [own]
    for fips in states:
        g = nyt2024.load_state_precincts(fips, cache_dir=str(cache / "elections"))
        if g is None:
            raise RuntimeError(f"no precinct polygons for state {fips}")
        parts.append(g[~g.representative_point().within(foot)][["geometry"]])
    return pd.concat(parts, ignore_index=True)


def _israel_stations(study_area: gpd.GeoDataFrame, cache: Path) -> gpd.GeoDataFrame:
    """Area nearest to each polling station, inside its locality."""
    from pycensus.clients.cbs import geography
    from pycensus.society.elections.regions.israel.knesset import loader as kn
    from shapely import MultiPoint, voronoi_polygons

    parts = []
    for loc in sorted({int(str(g)[:4]) for g in study_area["GEOID"]}):
        try:
            sa = geography.load_boundaries("statistical_area", str(loc))
            res = kn._ckan(kn.RESOURCES[25], loc, str(cache / "israel_elections"))
            b = sa.total_bounds
            pts = kn._polling_points(loc, res["שם ישוב"].iloc[0], (b[0] - .02, b[3] + .02, b[2] + .02, b[1] - .02), str(cache / "israel_elections"))
        except (KeyError, IndexError, ValueError, OSError):   # a locality without results
            continue
        inside, points = sa.union_all(), pts[["lng", "lat"]].dropna().drop_duplicates().to_numpy()
        areas = [inside] if len(points) < 2 else [a.intersection(inside) for a in voronoi_polygons(MultiPoint(points), extend_to=inside).geoms]
        parts.append(gpd.GeoDataFrame(geometry=areas, crs=4326))
    return pd.concat(parts, ignore_index=True)


def unit_polygons(city: str, cache_dir: Path, states: tuple = (), study: Path = Path(".")) -> Dict[str, gpd.GeoDataFrame]:
    """Real polygons of the city's units that no census level of its map has.

    A polling place or station stands for the area nearest to it inside its municipality.

    Args:
        city: City folder name.
        cache_dir: Studies' cache folder.
        states: US state FIPS codes of the area (US cities).
        study: Study folder.

    Returns:
        `{unit name: polygons}`.
    """
    cache = Path(cache_dir) / "pycensus"
    if city in ("boston", "san_francisco"):
        from pycensus.land.housing.regions.usa.housing.loader import zip_polygons

        box = tuple(gpd.read_parquet(_checkpoints(study, city) / "census_tract.parquet", columns=["geometry"]).to_crs(4326).total_bounds)
        return {"precinct": _us_precincts(city, cache, list(states)), "ZIP code (5-digit)": zip_polygons(box, str(cache / "usa_housing"))}
    if city == "concepcion":
        from pycensus.society.elections.regions.chile.gran_concepcion.servel import loader as servel

        raw = servel._raw(str(cache / "chile_elections"))
        return {"polling place": servel._national(raw, servel.load_blocs(servel.BLOCS_PATH, servel.ELECTIONS["national"]["key"]), None, geocode=False)[0]}
    if city == "toronto":
        from pycensus.society.elections.common import download
        from pycensus.society.elections.regions.canada.toronto.city_of_toronto.loader import PD_FED, _raw

        raw = _raw(str(cache))
        download(PD_FED, raw / "pd2025_shp.zip")
        shp = next((raw / "pd2025").rglob("*.shp"))   # extracted by the election loader
        return {"polling division": gpd.read_file(shp, where="FED_NUM>=35000 AND FED_NUM<36000")}
    if city == "guadalajara":
        from pycensus.society.elections.regions.mexico.guadalajara.ine_computos.loader import _raw, _sections

        return {"electoral section": _sections(_raw(str(cache)), None)}
    if city == "hamburg":
        from pycensus.economy.poverty.regions.germany.hamburg.sozialmonitoring import loader as soz
        from pycensus.society.elections.regions.germany.hamburg.wahlen_hamburg.loader import load_wahlbezirke

        return {"wahlbezirk": load_wahlbezirke(str(cache / "germany")),
                "statistical area": soz.load(data_dir=str(cache / "zensus_grid_data"))}
    if city == "beerseba":
        from pycensus.transport.mobility.regions.israel import cbs_commute

        areas = gpd.read_parquet(_checkpoints(study, city) / "census_statistical_area.parquet", columns=["GEOID", "geometry"])
        return {"sub-quarter / locality": cbs_commute.load(level="commute_area", cache_dir=str(cache)), "polling station": _israel_stations(areas, cache)}
    return {}


def _area(study: Path, city: str):
    """Union of the census levels of the city's map."""
    files = sorted(_checkpoints(study, city).glob("census_*.parquet"))
    return pd.concat([gpd.read_parquet(f, columns=["geometry"]).to_crs(4326) for f in files]).make_valid().union_all()


def _people(study: Path, city: str) -> gpd.GeoDataFrame:
    """Resolution-10 cell centres with their population."""
    d = pl.read_parquet(_checkpoints(study, city) / "h3_res10.parquet", columns=["h3_cell", "population"])
    d = d.filter(pl.col("population") > 0)
    cells = d["h3_cell"].to_list()
    ll = np.array([h3.cell_to_latlng(c if isinstance(c, str) else h3.int_to_str(c)) for c in cells])
    return gpd.GeoDataFrame({"population": d["population"].to_numpy()}, geometry=gpd.points_from_xy(ll[:, 1], ll[:, 0]), crs=4326)


def label(study: Path, city: str, cache_dir: Path) -> tuple:
    """Labels of the city's units.

    Args:
        study: Study folder.
        city: City folder name.
        cache_dir: Studies' cache folder.

    Returns:
        `({unit: label}, {unit: (polygons, {class: share of the people})})`.
    """
    from geohierarchy.cache import set_cache_root
    from pycensus.land.urbanization import polygon_resolution

    set_cache_root(Path(cache_dir))
    states = ()
    if city in ("boston", "san_francisco"):
        ids = pd.read_parquet(_checkpoints(study, city) / "census_tract.parquet", columns=["GEOID"])["GEOID"]
        states = tuple(sorted({str(g)[:2] for g in ids}))
    area, people = _area(study, city), _people(study, city)
    labels, detail = {}, {}
    for unit, g in unit_polygons(city, cache_dir, states, study).items():
        g = g[["geometry"]].to_crs(4326)
        g = g.set_geometry(g.make_valid()).reset_index(drop=True)
        g = g.iloc[np.sort(g.sindex.query(area, predicate="intersects"))].reset_index(drop=True)
        cls = np.asarray(polygon_resolution(g))
        j = gpd.sjoin(people, g, how="inner", predicate="within")
        j = j[~j.index.duplicated()]
        total = j["population"].sum()
        if not total:
            continue
        share = np.bincount(cls[j["index_right"].to_numpy()], weights=j["population"].to_numpy(), minlength=4) / total
        labels[unit] = max(k for k in range(4) if share[k:].sum() >= 0.5 - 1e-9)
        detail[unit] = (len(g), {k: round(100 * float(v), 1) for k, v in enumerate(share)}, round(float(total / people["population"].sum()) * 100, 1))
    return labels, detail


def main() -> None:
    """Write `<city>/results/unit_labels.json` of each city."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study", type=Path)
    ap.add_argument("cache", type=Path)
    ap.add_argument("cities", nargs="+")
    a = ap.parse_args()
    for city in a.cities:
        labels, detail = label(a.study, city, a.cache)
        (a.study / city / "results" / "unit_labels.json").write_text(json.dumps(labels), encoding="utf-8")
        print(city, labels, detail, flush=True)


if __name__ == "__main__":
    main()
