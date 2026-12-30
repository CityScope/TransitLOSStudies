"""Census loaders of Germany, Chile, Canada, Andorra and the Hamburg survey."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import geopandas as gpd
from geohierarchy import GeoHierarchy
from geohierarchy.aggregation import Sum

from .base import (
    _election_columns,
    _h3_cell_centroids,
    _merge_elections,
    _restore_population_prefix,
)


TORONTO_PROFILE_KEEP_COLUMNS = set()   # filled below from the pycensus toronto schema


def _toronto_profile_levels(cache_dir: Any) -> tuple:
    """Dissemination areas first when the Ontario Census Profile is on disk (manual download), then neighbourhoods."""
    f = Path(cache_dir) / "canada" / "raw" / "census_profile" / "98-401-X2021006_Ontario_eng_CSV.zip"
    return ("dissemination-area", "neighbourhood") if f.is_file() else ("neighbourhood",)


def _toronto_profile_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """City of Toronto 2021 census profile, with election results per dissemination area."""
    from pycensus.clients import toronto

    gdf = toronto.load(aoi=aoi, level=level, data_dir=str(Path(cache_dir) / "toronto_profile_data"), canada_dir=str(Path(cache_dir) / "canada"))
    gdf = _restore_population_prefix(gdf, "statcan")
    if str(level).startswith(("dissem", "da")):   # federal 2025, Ontario 2025 and Toronto 2022 mayor results per dissemination area
        from pycensus.society.elections.regions.canada.toronto import city_of_toronto as el

        for scope in ("national", "state", "municipal"):
            try:
                # federal and Ontario: all polling divisions of the area
                t = el.load(scope, level="da", census_geometry={"da": gdf[["GEOID", "geometry"]]},
                            area=gdf.to_crs(4326).union_all() if scope != "municipal" else None)
                gdf = _merge_elections(gdf, t, TORONTO_PROFILE_KEEP_COLUMNS, "statcan_")
            except Exception as exc:  # pragma: no cover - network/data availability varies
                print(f"[pipeline] skipping Toronto election {scope}: {exc}")
    return gdf
MID_HAMBURG_KEEP_COLUMNS: set = set()


def _mid_hamburg_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """Trip shares by main mode (`midhh_`): `bezirk` = Hamburg's 7 Bezirke (MiD 2023), `kreis` = surrounding Kreise (MiD 2017)."""
    from pycensus.transport.mobility.regions.germany.hamburg import mid as mid_hamburg

    g = mid_hamburg.kreise(data_dir=str(Path(cache_dir) / "germany")) if level == "kreis" else mid_hamburg.bezirke(cache_dir=str(cache_dir))
    g = g[g.intersects(aoi.to_crs(4326).union_all())] if aoi is not None else g
    keep = [c for c in g.columns if c.endswith("_share")]
    return g[["GEOID", "geometry", *keep]].rename(columns={c: "midhh_" + c for c in keep}).reset_index(drop=True)


# StatCan: size, income, tenure, education and commute only at dissemination area, Ontario (else NaN).
# Names follow the `<prefix><column>` keep convention of `_join_polygon_stats`.
CANADA_KEEP_COLUMNS = {
    "statcan_population",
    "statcan_households",
    "statcan_dwellings",
    "statcan_householdSizeMean",
    "statcan_medianHouseholdIncome",
    "statcan_meanHouseholdIncome",
    "statcan_ownerHouseholds",
    "statcan_renterHouseholds",
    "statcan_educationTotalPopulation",
    "statcan_educationPrimaryOrLessPopulation",
    "statcan_educationSecondaryPopulation",
    "statcan_educationOtherTertiaryPopulation",
    "statcan_educationUniversityPopulation",
    "statcan_commuteTotalPopulation",
    "statcan_carCommuters",
    "statcan_publicTransportCommuters",
    "statcan_walkCommuters",
    "statcan_bikeCommuters",
    # immigrants: Ontario dissemination areas (98-401-X2021006)
    "statcan_foreignBornPopulation",
    # workplaces by workplace, municipality (StatCan 98-10-0459); excludes home and no-fixed-address workers
    "statcan_workplaces",
}

# Finest first; block counts from the 2021 Geographic Attribute File (92-151-X).
CANADA_LEVELS: tuple[str, ...] = ("dissemination-block", "dissemination-area", "municipality", "province")


def _canada_census_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """StatCan census levels; raises ValueError when no census value is returned (`states` ignored)."""
    from pycensus.clients.statcan import statcan

    gdf = statcan.load(aoi=aoi, level=level, cache_dir=str(cache_dir), data_dir=str(Path(cache_dir) / "canada"))
    data_cols = [c for c in gdf.columns if c not in ("GEOID", "geometry")]
    if gdf.empty or not data_cols or not gdf[data_cols].notna().any().any():
        # No census value at all (StatCan outage): not a census level.
        raise ValueError(f"StatCan returned no census values for level {level!r}")
    return _restore_population_prefix(gdf, "statcan")


# Andorra parishes; buildingCount 2019, businesses current, foreignBorn by nationality: all ignore the year.
ANDORRA_KEEP_COLUMNS = {
    "estadisticaad_population",
    "estadisticaad_buildingCount",
    "estadisticaad_activeBusinessCount",
    "estadisticaad_foreignBornPopulation",
}

ANDORRA_LEVELS: tuple[str, ...] = ("parish", "nation")


GERMANY_ELECTION_KEEP: set = set()


def _hamburg_elections_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """Hamburg Wahlbezirk polygons with the latest Bundestag, Buergerschaft and Bezirksversammlung results."""
    from pycensus.society.elections.regions.germany.hamburg import wahlen_hamburg as el
    from pycensus.society.elections.regions.germany.hamburg.wahlen_hamburg.loader import load_wahlbezirke

    data_dir = str(Path(cache_dir) / "germany")
    out = load_wahlbezirke(data_dir)
    for fn in (el.load_bundestag_2025, el.load_buergerschaft_2025, el.load_bezirksversammlung_2024):
        try:
            t = fn(level="wahlbezirk", data_dir=data_dir)
            out = out.merge(t[["GEOID", *_election_columns(t, GERMANY_ELECTION_KEEP)]], on="GEOID", how="left")
        except Exception as exc:  # pragma: no cover - network/data availability varies
            print(f"[pipeline] skipping Hamburg election {fn.__name__}: {exc}")
    return out


def _andorra_census_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """Andorra census by parish or nation, with 2023 election results per parish."""
    from pycensus.clients.estadisticaad import estadisticaad

    gdf = estadisticaad.load(aoi=aoi, level=level, cache_dir=str(cache_dir))
    gdf = _restore_population_prefix(gdf, "estadisticaad")
    if level == "parish":   # Consell General 2023 and Comunals 2023 (parish = the finest published level)
        from pycensus.society.elections.regions.andorra import eleccions_ad as el

        for fn in (el.load_consell_general_2023, el.load_comunals_2023):
            try:
                t = fn(data_dir=str(Path(cache_dir) / "andorra"))
                gdf = _merge_elections(gdf, t, ANDORRA_KEEP_COLUMNS, "estadisticaad_")
            except Exception as exc:  # pragma: no cover
                print(f"[pipeline] skipping Andorra election {fn.__name__}: {exc}")
    return gdf


# Chile INE/DPA, Censo 2017 (prefix "ine_cl").
CHILE_KEEP_COLUMNS = {
    "ine_cl_population", "ine_cl_malePopulation", "ine_cl_femalePopulation",
    "ine_cl_urbanPopulation", "ine_cl_ruralPopulation", "ine_cl_households",
}

CHILE_LEVELS: tuple[str, ...] = ("distrito", "comuna", "provincia", "region")


def _chile_census_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """Chile INE census (distrito, comuna, provincia, region)."""
    from pycensus.clients.ine_chile import ine

    gdf = ine.load(aoi=aoi, level=level, cache_dir=str(cache_dir), data_dir=str(Path(cache_dir) / "chile"))
    return _restore_population_prefix(gdf, "ine_cl")


CHILE_MANZANA_KEEP_COLUMNS = set()   # filled below from the pycensus chile ine_manzana schema


def _chile_map_census_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """Chile levels of the results: INE manzana table or the zone service levels."""
    if level == "manzana":
        return _chile_manzana_loader(aoi, states, level, cache_dir)
    return _chile_census_loader(aoi, states, level, cache_dir)


def _chile_manzana_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """Chile INE manzana table with the 2025 presidential runoff (Servel preliminary)."""
    from pycensus.clients.ine_chile.ine import manzana

    gdf = _restore_population_prefix(manzana.load(aoi=aoi, data_dir=str(Path(cache_dir) / "chile")), "ine_cl")
    try:   # 2025 presidential runoff (Servel preliminary; mesa -> local de votacion -> H3 -> manzana)
        from pycensus.society.elections.regions.chile.gran_concepcion import servel as el

        wp_name = "chl_pop_2025_CN_100m_R2025A_v1.tif"
        wp = next((q for q in (Path(cache_dir) / "worldpop" / wp_name, Path(cache_dir).parent / "worldpop" / wp_name,
                               Path(cache_dir).parent.parent / "cache" / "worldpop" / wp_name, Path(cache_dir).parent / "cache" / "worldpop" / wp_name) if q.is_file()), Path(wp_name))
        t = el.load("national", level="manzana", aoi=aoi, census_geometry={"manzana": gdf[["GEOID", "geometry"]]}, cache_dir=str(Path(cache_dir) / "chile_elections"),
                    worldpop_path=str(wp) if wp.is_file() else None)
        gdf = _merge_elections(gdf, t, CHILE_MANZANA_KEEP_COLUMNS, "ine_cl_")
    except Exception as exc:  # pragma: no cover - network/data availability varies
        print(f"[pipeline] skipping Chile election join: {exc}")
    return gdf


# Chile Casen small-area poverty, comuna only (prefix "casen_cl").
CHILE_CASEN_KEEP_COLUMNS = {"casen_cl_povertyRate", "casen_cl_povertyRateMultidimensional"}

CHILE_CASEN_LEVELS: tuple[str, ...] = ("comuna",)


def _chile_casen_census_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """Chile Casen small-area poverty estimates, comuna level."""
    from pycensus.economy.poverty.regions.chile import casen

    return casen.load(aoi=aoi, level=level, cache_dir=str(cache_dir), data_dir=str(Path(cache_dir) / "chile"))


# Chile SII dependent workers by employer's comuna, data year 2015; unmatched names are dropped.
CHILE_SII_KEEP_COLUMNS = {"sii_cl_workplaces"}

CHILE_SII_LEVELS: tuple[str, ...] = ("comuna",)


def _chile_sii_census_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """Chile SII workplaces by workplace, comuna level (data year 2015)."""
    from pycensus.economy.employment.regions.chile import sii

    return sii.load(aoi=aoi, level=level, cache_dir=str(cache_dir), data_dir=str(Path(cache_dir) / "chile"))


# Destatis population; municipalities are GISCO LAU 2021 (others 31.12.2022), without sex counts.
GERMANY_KEEP_COLUMNS = {
    "destatis_population",
    "destatis_malePopulation",
    "destatis_femalePopulation",
    # foreign population (table 12521-0040), "kreis" only
    "destatis_foreignBornPopulation",
}

# "grid" is excluded from the H3 join: it is filled by `_join_zensus_grid_population`.
GERMANY_ADMIN_LEVELS: tuple[str, ...] = ("gemeinde", "kreis", "bundesland", "nation")

# Map census levels: the admin levels plus the Zensus 100 m grid.
GERMANY_LEVELS: tuple[str, ...] = ("grid", *GERMANY_ADMIN_LEVELS)


def _germany_census_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """Destatis administrative census levels."""
    from pycensus.clients.destatis.destatis import loader as destatis_loader

    gdf = destatis_loader.load(
        aoi=aoi, level=level, cache_dir=str(cache_dir), data_dir=str(Path(cache_dir) / "germany")
    )
    return _restore_population_prefix(gdf, "destatis")


# Native cell size of the Zensus 2022 grid (m).
GERMANY_ZENSUS_GRID_CELL_SIZE_M = 100.0


def _germany_grid_census_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """Zensus 2022 100 m grid cells as their own polygons (resampling by centroid leaves gaps).

    Empty GeoDataFrame outside Germany.
    """
    from pycensus.clients.destatis.zensus_grid import loader as zensus_loader

    grid = zensus_loader.load(aoi=aoi, data_dir=str(Path(cache_dir) / "zensus_grid_data"))
    if grid.empty:
        return gpd.GeoDataFrame({"GEOID": [], "population": []}, geometry=[], crs=4326)
    return grid


def _germany_map_census_loader(aoi: Any, states: Any, level: str, cache_dir: Any) -> gpd.GeoDataFrame:
    """Germany map loader: `grid` from the Zensus grid, other levels from Destatis."""
    if level == "grid":
        return _germany_grid_census_loader(aoi, states, level, cache_dir)
    return _germany_census_loader(aoi, states, level, cache_dir)


def zensus_cells(extra: gpd.GeoDataFrame, hierarchy: GeoHierarchy, level: str, weight_of: dict) -> dict:
    """Zensus 100 m table columns on the H3 cells of `level`.

    Counts are split by overlapping area (0 where none); averages and rates are weighted by households or people of the publishing squares.

    Args:
        extra: `zensus_grid.load_extra` with `_people`, the people of each square.
        hierarchy: GeoHierarchy with the cells (`h3_cell`).
        level: Level name.
        weight_of: {average or rate column: weight column}.

    Returns:
        {column: Series by h3_cell}.
    """
    e = extra[~extra.geometry.is_empty].copy()
    e["geometry"] = e.to_crs(e.estimate_utm_crs()).geometry.buffer(-1.0).to_crs(e.crs)
    e = e[~e.geometry.is_empty]
    names = [c for c in e.columns if c not in ("GEOID", "geometry", "_people")]
    counts, means = [c for c in names if c not in weight_of], [c for c in names if c in weight_of]
    for c in means:
        w = e["_people"] if weight_of[c] == "population" else e[weight_of[c]].fillna(e["_people"] / 2.0)   # hidden households: two people each
        w = w.where(e[c].notna(), 0.0).astype(float)
        e["_w_" + c], e["_x_" + c] = w, w * e[c].fillna(0.0).astype(float)
    e[counts] = e[counts].fillna(0.0).astype(float)
    sums = counts + [p + c for c in means for p in ("_w_", "_x_")]
    hierarchy.add_vector_data(e[sums + ["geometry"]], level=level, columns=sums, agg=Sum(geoweighted=True), fill_null=0.0)
    t = hierarchy[level].set_index("h3_cell")
    out = {c: t[c].fillna(0.0) for c in counts}
    out.update({c: (t["_x_" + c] / t["_w_" + c].where(t["_w_" + c] > 0)) for c in means})
    return out


def _join_zensus_grid_population(
    h3_grid: gpd.GeoDataFrame, aoi: gpd.GeoDataFrame, cache_dir: Path
) -> gpd.GeoDataFrame:
    """Replace WorldPop `population` with the Zensus 2022 100 m grid, area-weighted and mass-conserving.

    The WorldPop figure is kept as `population_worldpop`; also joins the extra Zensus tables and Hamburg's Sozialmonitoring.

    Args:
        h3_grid: H3 cells with `h3_cell`, `geometry`, `population`.
        aoi: Study area.
        cache_dir: Cache folder.

    Returns:
        The new grid, or `h3_grid` unchanged if the area has no Zensus cells.
    """
    from pycensus.clients.destatis.zensus_grid import loader as zensus_loader

    grid = zensus_loader.load(aoi=aoi, data_dir=str(Path(cache_dir) / "zensus_grid_data"))
    if grid.empty:
        print("[pipeline] Zensus grid returned 0 cells for this AOI -- keeping WorldPop-derived population")
        return h3_grid

    grid = grid[["GEOID", "population", "geometry"]].copy()
    grid["population"] = grid["population"].astype(float)
    grid["_zensus_idx"] = grid.index

    # Shrink squares by 1 m so cells that only touch get no people.
    grid["geometry"] = grid.to_crs(grid.estimate_utm_crs()).geometry.buffer(-1.0).to_crs(grid.crs)
    grid = grid[~grid.geometry.is_empty]

    hierarchy = GeoHierarchy(crs=h3_grid.crs)
    hierarchy.add_level(
        "_zensus_h3", h3_grid[["h3_cell", "geometry"]].copy(), id_col="h3_cell"
    )
    hierarchy.add_vector_data(
        grid,
        level="_zensus_h3",
        columns=["population"],
        agg=Sum(geoweighted=True),
        fill_null=0.0,
    )
    zensus_by_cell = (
        hierarchy["_zensus_h3"][["h3_cell", "population"]]
        .set_index("h3_cell")["population"]
    )

    h3_grid = h3_grid.copy()
    h3_grid["population_worldpop"] = h3_grid["population"]
    h3_grid["population"] = h3_grid["h3_cell"].map(zensus_by_cell).fillna(0.0)
    if "area_m2" in h3_grid.columns:
        h3_grid["pop_density"] = h3_grid["population"] / (h3_grid["area_m2"] / 1e6)

    # Extra Zensus 2022 tables, same area-weighted split.
    try:
        extra = zensus_loader.load_extra(aoi=aoi, data_dir=str(Path(cache_dir) / "zensus_grid_data"))
        extra["_people"] = extra["GEOID"].map(grid.set_index("GEOID")["population"]).fillna(0.0)
        for c, v in zensus_cells(extra, hierarchy, "_zensus_h3", zensus_loader.WEIGHT_OF).items():
            h3_grid[f"destatis_{c}"] = h3_grid["h3_cell"].map(v).to_numpy()
        extra_cols = [c for c in extra.columns if c not in ("GEOID", "geometry", "_people")]
        print(f"[pipeline] Zensus grid extra tables joined: {len(extra_cols)} columns")
    except Exception as exc:   # noqa: BLE001 -- extras are optional
        print(f"[pipeline] Zensus grid extra tables skipped: {type(exc).__name__}: {str(exc)[:120]}")

    # Hamburg Sozialmonitoring: class of the area holding the cell centre.
    try:
        from pycensus.economy.poverty.regions.germany.hamburg.sozialmonitoring import loader as soz_loader

        soz = soz_loader.load(aoi=aoi, data_dir=str(Path(cache_dir) / "zensus_grid_data"))
        cents = gpd.GeoDataFrame(geometry=_h3_cell_centroids(h3_grid["h3_cell"]), crs=4326)
        hit = gpd.sjoin(cents, soz[["socialStatusIndex", "socialDynamicsIndex", "geometry"]], how="left", predicate="within")
        hit = hit[~hit.index.duplicated(keep="first")]
        h3_grid["socialStatusIndex"] = hit["socialStatusIndex"].reindex(range(len(h3_grid))).to_numpy()
        h3_grid["socialDynamicsIndex"] = hit["socialDynamicsIndex"].reindex(range(len(h3_grid))).to_numpy()
        print(f"[pipeline] Hamburg Sozialmonitoring joined: {int(h3_grid['socialStatusIndex'].notna().sum()):,} cells")
    except Exception as exc:  # noqa: BLE001
        print(f"[pipeline] Hamburg Sozialmonitoring skipped: {type(exc).__name__}: {str(exc)[:120]}")

    total_zensus_grid = float(grid["population"].sum())
    total_on_h3 = float(h3_grid["population"].sum())
    total_worldpop = float(h3_grid["population_worldpop"].sum())
    print(
        f"[pipeline] Zensus grid -> H3 population: {len(grid):,} real 100m cells, "
        f"{total_zensus_grid:,.0f} people -> {total_on_h3:,.0f} on {len(h3_grid):,} H3 cells "
        f"(WorldPop-derived total was {total_worldpop:,.0f}); replacing `population` "
        "(WorldPop kept as `population_worldpop`)"
    )
    return h3_grid

# BA "Arbeitsmarkt kommunal": social-security workplaces at the workplace, municipality level.
GERMANY_BA_KEEP_COLUMNS = {"ba_workplaces"}
GERMANY_BA_LEVELS: tuple[str, ...] = ("gemeinde", "kreis")

# BA Gemeindedaten: only the commuter fields (its workplaces total equals `ba_workplaces`).
GERMANY_BA_PENDLER_KEEP_COLUMNS = {
    "ba_pendler_sameGemeindeWorkers",
    "ba_pendler_einpendler",
    "ba_pendler_auspendler",
    "ba_pendler_residentWorkers",
}
