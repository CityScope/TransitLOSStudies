"""Spanish survey areas behind the observed shares of the ranking tab, and the municipalities with services probably missing.

Surveys are those of the fit (``data/national_fit``). Share: transit / (transit + motorized) of all trips; commuting-only surveys count converted (``fit/unit_rules.py``) and are marked.
"""
from __future__ import annotations

import functools
import logging
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
import shapely
from country_spec import HERE, SPAIN
from geohierarchy.h3_vector import cell_centres, cell_text
from landuse import EXTRACTS
from transitlos.country import packs, ranking, share_points
from transitlos.country.tables import section_of
from transitlos.scoring import share_groups
from transitlos.web import area_names

sys.path.insert(0, str(HERE / "fit"))
import unit_rules  # noqa: E402

log = logging.getLogger(__name__)
DATA = HERE / "data" / "national_fit"
INE_NAMES = {"La Coruña": "Coruña, A", "Baleares (Islas Baleares)": "Balears, Illes", "Álava": "Araba/Álava", "Santa Cruz de Tenerife": "Santa Cruz deTenerife", "Alicante": "Alicante/Alacant",
             "Castellón": "Castellón/Castelló", "Valencia": "Valencia/València"}     # as INE writes them in its table


def _survey_cells() -> pd.DataFrame:
    """The people of the country by survey area: ``unit, share, commute, pop, section`` and the service near them (``any90, bus60``)."""
    used = pl.scan_parquet(DATA / "units_used.parquet").with_row_index("unit").select(pl.col("unit").cast(pl.Int32), share=pl.when(pl.col("left_out") != "no survey value").then("share"), commute=~pl.col("real"))
    d = unit_rules.cells().filter((pl.col("pop") > 0) & pl.col("place").is_in(SPAIN.finished())).lazy().join(used, on="unit", how="left", maintain_order="left").collect()
    d = d.with_columns(pl.col("commute").fill_null(False), (pl.col("place") + ":" + pl.col("unit").cast(pl.String)).alias("unit"))
    lat, lon = cell_centres(d["id"].to_numpy())
    points, section = shapely.points(lon, lat), np.full(len(d), None, object)
    for (code,), rows in d.with_row_index("row").group_by("place"):
        rows = rows["row"].to_numpy()
        section[rows] = section_of(SPAIN, code, points[rows])
    return d.with_columns(pl.Series("section", section.tolist(), dtype=pl.String)).drop_nulls("section").to_pandas()


def missing(cells: pd.DataFrame) -> set:
    """The municipalities whose services are probably missing from the feeds (``transitlos.transit.missing_services``), with or without a survey."""
    muni, names = pd.factorize(cells["section"].astype(str).str[:5])
    bad = np.zeros(len(names), bool)
    for why, k in unit_rules.signs()(cells.assign(unit=muni), len(names)):
        bad |= k
        log.info(f"services probably missing, {why}: {int(k.sum())} municipalities")
    return set(names[bad])


def coarse() -> list:
    """The surveys that publish larger areas only: the comarques around Barcelona (all trips) and the provinces (INE, the way to work, converted as in the fit)."""
    from pycensus.transport.mobility.regions.spain import ecepov
    from pycensus.transport.mobility.regions.spain.barcelona import emef

    modes = emef.mode_shares(by="comarca")
    barcelona = (modes["share_transit"] / (1 - modes["share_walk"] - modes["share_bicycle"])).rename(emef.COMARCA)
    names = gpd.read_parquet(HERE / "additional_data" / "province_geometry.geoparquet").set_index("GEOID")["name"].replace(INE_NAMES)
    key = {ecepov.norm_name(n): v["public"] / (v["public"] + v["private"]) for n, v in ecepov.provinces().items()}
    ratio = unit_rules.commute_ratio()[1].mean()
    province = {c: key[ecepov.norm_name(n)] * ratio for c, n in names.items()}
    return [(emef.comarca_of_municipality(), barcelona.to_dict(), False), ({c: c for c in province}, province, True)]


def add(chunks: Path) -> None:
    """Adds the survey shares and the missing-service marks to the ranking of a map."""
    cells = _survey_cells()
    ranking.add_shares(SPAIN, chunks, cells, missing(cells), coarse())


def _names(areas: gpd.GeoDataFrame, ids: np.ndarray, of: np.ndarray, people: np.ndarray, places: gpd.GeoDataFrame, towns: gpd.GeoDataFrame) -> list:
    """Name of every survey area: its municipality, with the neighbourhood for smaller areas."""
    lat, lon = cell_centres(ids)
    at = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs=4326).to_crs(SPAIN.metric_crs)
    text = area_names.describe(np.column_stack([at.x, at.y]), people, of, len(areas), places, towns)
    for i in np.flatnonzero(areas["level"].to_numpy() == "Municipality"):
        hit = towns[towns.contains(areas.geometry.iloc[[i]].to_crs(towns.crs).representative_point().iloc[0])]
        text[i] = hit["name"].iloc[0] if len(hit) else ""
    return text


def points(out: Path) -> None:
    """The survey areas used in the fit with their mean level of service, for the graph of the Scoring tab (``transitlos.country.share_points``), and the names of the places of Spain for the cards of its dots."""
    places, towns = (pd.concat(t, ignore_index=True).to_crs(SPAIN.metric_crs) for t in zip(*(area_names.load_names(None, f, (8,)) for f in EXTRACTS if f.is_file())))
    area_names.write_places(out / SPAIN.web / "places.json", places, towns)
    packs.share_levels(SPAIN, out, functools.partial(_names, places=places, towns=towns))      # again, with the areas' names
    used, parts = pl.read_parquet(DATA / "units_used.parquet").with_row_index("unit").with_columns(pl.col("unit").cast(pl.Int32)), []
    cells = unit_rules.cells().filter((pl.col("unit") >= 0) & (pl.col("pop") > 0)).with_columns(pl.col("id").pipe(lambda c: c.map_batches(lambda x: pl.Series(cell_text(x.to_numpy())), return_dtype=pl.String)).alias("h3"))
    for code in SPAIN.finished([c for c in used["place"].unique(maintain_order=True)]):
        folder = SPAIN.unit(code) / "scoring"
        c = cells.lazy().filter(pl.col("place") == code)
        for name, file, column, key in (("fit", folder / "fit_cells_national.parquet", "los_fit", "h3"), ("literature", folder / "scores_default.parquet", "los", "h3"), ("smod", SPAIN.downloads(code) / "h3_res11.parquet", share_groups.SMOD, "h3_cell")):
            c = c.join(pl.scan_parquet(file).select(h3=pl.col(key).cast(pl.String), **{name: column}).unique("h3", keep="first"), on="h3", how="left", maintain_order="left")
        table = SPAIN.downloads(code) / "h3_res11.parquet"
        census = [k for k in share_groups.COLUMNS if k != share_groups.SMOD and k in pl.read_parquet_schema(table)]
        c = c.drop(census, strict=False).join(pl.scan_parquet(table).select(pl.col("h3_cell").cast(pl.String).alias("h3"), *census).unique("h3", keep="first"), on="h3", how="left", maintain_order="left")
        c, u = c.collect(), used.filter(pl.col("place") == code)
        n, unit, people = len(u), c["unit"].to_numpy() - u["unit"][0], c["pop"].to_numpy()
        mean = lambda k: np.bincount(unit, people * c[k].cast(pl.Float64).fill_null(0).to_numpy(), n) / np.maximum(np.bincount(unit, people, n), 1e-9)   # noqa: E731, B023
        lat, lon = cell_centres(c["id"].to_numpy())
        at = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs=4326).to_crs(SPAIN.metric_crs)
        xy = np.column_stack([at.x, at.y])
        k = area_names.middle_cells(xy, people, unit, n)
        where = [[t, round(float(lon[i]), 4), round(float(lat[i]), 4)] for t, i in zip(area_names.describe(xy, people, unit, n, places, towns), k)]
        parts.append(u.drop("unit").to_pandas().assign(unit=code, where=where, fit=mean("fit"), literature=mean("literature"), converted=~u["real"].to_numpy(), fine=(u["real"] & ~u["GEOID"].str.starts_with("ine_urban")).to_numpy(), smod=share_groups.main_class(unit, people, c["smod"].to_pandas(), n),
                                                      **share_groups.area_means(unit, people, c.select(census).to_pandas(), n)))
    a = pd.concat(parts, ignore_index=True)
    n = share_points.write(SPAIN, out, a[a["weight"] > 0], {"Fit": "fit", "Literature": "literature"}, "Province")
    log.info(f"{n} survey areas in the graph of the transit share")
