"""Write the four analysis areas of each city (official metro, municipality, UN metro, UN core) and their union, `aoi.gpkg`.

    python areas.py [--dry] [--keep-aoi] [city ...]     # from city_science_network/

Writes `additional_data/<city>/*.gpkg`. Sources: GADM 4.1, US Census cartographic boundaries 2023, GHS-FUA R2019A,
GHS-UCDB R2024A, `aoi_prev.gpkg` (previous official-metro files) and Nominatim polygons (Israel).
"""
from __future__ import annotations

import re
import sys
import tempfile
import zipfile
from pathlib import Path
from collections.abc import Callable

import geopandas as gpd
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT.parent / "tools"))
from pycensus.geometry.census_units.worldwide import un_metro_areas as un
from studytools.city_core import _geocode_admin_polygon
from studytools.inputs import fetch_file

CACHE = ROOT.parent / "cache"
GADM = CACHE / "gadm"
TMP = Path(tempfile.gettempdir())
EQ = "EPSG:6933"
POINTS = {"toronto": (-79.38, 43.65), "boston": (-71.06, 42.36), "san_francisco": (-122.42, 37.77), "hamburg": (9.99, 53.55), "taipei": (121.56, 25.04),
          "gipuzkoa": (-1.98, 43.32), "beerseba": (34.79, 31.25), "concepcion": (-73.05, -36.82), "guadalajara": (-103.35, 20.67), "shanghai": (121.47, 31.23),
          "andorra": (1.52, 42.51)}


def norm(s: object) -> str:
    """Name without accents, case and punctuation."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower().replace("á", "a").replace("é", "e").replace("í", "i").replace("ó", "o").replace("ú", "u").replace("ñ", "n").replace("ü", "u"))


def gadm_table(code: str) -> gpd.GeoDataFrame:
    """GADM 4.1 areas of a level (``ESP_4``), downloaded once into the shared cache."""
    f = GADM / f"gadm41_{code}.json"
    if not f.is_file():
        z = f.with_suffix(".json.zip")
        fetch_file(f"https://geodata.ucdavis.edu/gadm/gadm4.1/json/{z.name}", z)
        with zipfile.ZipFile(z) as archive:
            archive.extract(f.name, GADM)
        z.unlink()
    return gpd.read_file(f).to_crs(4326)


def gadm(code: str, col: str, names: list[str], **flt: str) -> BaseGeometry:
    """Union of the named GADM areas.

    Args:
        code: GADM level, e.g. ``ESP_4``.
        col: Name column.
        names: Areas to select.
        **flt: Column = value filters.

    Returns:
        Geometry in WGS84.

    Raises:
        AssertionError: A name is not found.
    """
    g = gadm_table(code)
    for k, v in flt.items():
        g = g[g[k].map(norm) == norm(v)]
    want = {norm(n) for n in names}
    sel = g[g[col].map(norm).isin(want)]
    missing = want - set(sel[col].map(norm))
    assert not missing, f"{code}: not found {missing}"
    return unary_union(sel.geometry.values)


def previous(city: str, name: str | None = None) -> BaseGeometry:
    """Geometry of the city's `aoi_prev.gpkg`, or of one of its areas."""
    g = gpd.read_file(ROOT / "additional_data" / city / "aoi_prev.gpkg").to_crs(4326)
    if name is not None:
        col = next(c for c in ("municipality", "Kreis", "name") if c in g.columns)
        g = g[g[col] == name]
        assert len(g) == 1, (city, name, len(g))
    return unary_union(g.geometry.values)


def us_geom(level: str, state: str, geoid: str, year: int = 2023) -> BaseGeometry:
    """Official US area from pycensus (TIGER/Line).

    Args:
        level: Census level, e.g. CBSA or place.
        state: State code.
        geoid: End of the GEOID.
        year: Boundary vintage.

    Returns:
        Geometry in WGS84.

    Raises:
        AssertionError: No area matches.
    """
    from pycensus.clients.us_census.geography import load_boundaries
    g = load_boundaries(level, state, year, erase_water=True)
    col = next(c for c in ("GEOID", "GEOIDFQ") if c in g.columns)
    sel = g[g[col].astype(str).str.endswith(geoid)]
    assert len(sel) >= 1, (level, state, geoid)
    return unary_union(sel.to_crs(4326).geometry.values)


def tiger(url: str, name: str, sel: Callable) -> BaseGeometry:
    """Union of the selected shapes of a zipped shapefile.

    Args:
        url: Zip URL.
        name: File name in the temporary folder.
        sel: GeoDataFrame -> boolean mask.

    Returns:
        Geometry in WGS84.
    """
    z = TMP / name
    if not z.is_file():
        import requests
        z.write_bytes(requests.get(url, timeout=600).content)
    d = TMP / (name + "_x")
    zipfile.ZipFile(z).extractall(d)
    g = gpd.read_file(next(d.glob("*.shp"))).to_crs(4326)
    return unary_union(g[sel(g)].geometry.values)


def osm(query: str) -> BaseGeometry:
    """Nominatim administrative polygon of a query."""
    return _geocode_admin_polygon(query).to_crs(4326).geometry.iloc[0]


def hole_free(geom: BaseGeometry) -> BaseGeometry:
    """The polygons without their holes."""
    from shapely.geometry import Polygon
    from shapely.geometry import MultiPolygon
    if geom.geom_type == "Polygon":
        return Polygon(geom.exterior)
    return MultiPolygon([Polygon(p.exterior) for p in geom.geoms])


def official(city: str) -> tuple[BaseGeometry, BaseGeometry, str]:
    """Official metro area, municipality and source text of a city."""
    if city == "andorra":
        return gadm("AND_1", "COUNTRY", ["Andorra"]), gadm("AND_1", "NAME_1", ["Andorra la Vella"]), "Principality of Andorra (whole country)"
    if city == "beerseba":
        # Approximation of the CBS metro area: core + the outer ring's local and regional councils.
        def _try(q: str) -> BaseGeometry | None:
            """`osm`, None when it fails."""
            try:
                return osm(q)
            except Exception as exc:   # no Nominatim polygon: skipped and printed
                print("   skipped", q, str(exc)[:60]); return None
        parts = [_try(q) for q in ("Beersheba, Israel", "Omer, Israel", "Lehavim, Israel", "Meitar, Israel", "Tel Sheva, Israel", "Rahat, Israel", "Kuseife, Israel",
                                  "Hura, Israel", "Lakiya, Israel", "Segev Shalom, Israel", "Arara BaNegev, Israel", "Shaqib al-Salam, Israel",
                                  "Bnei Shimon Regional Council, Israel", "Neve Midbar Regional Council, Israel")]
        parts = [p for p in parts if p is not None]
        muni = gpd.read_file(ROOT / "additional_data" / "beerseba" / "aoi_city.gpkg").to_crs(4326).union_all()
        return unary_union(parts), muni, "CBS Beer Sheva metropolitan area: Beersheba + outer-ring local authorities"
    if city == "boston":
        return us_geom("core_based_statistical_area", "MA", "14460"), us_geom("place", "MA", "2507000"), "OMB Boston-Cambridge-Newton MA-NH metropolitan statistical area (CBSA 14460), pycensus geometry loader"
    if city == "concepcion":
        return previous(city), previous(city, "Concepción"), "Area Metropolitana del Gran Concepcion, Decreto 326/2023 Ministerio del Interior (11 comunas)"
    if city == "gipuzkoa":
        # Whole province from GADM (coastline-clipped).
        g4 = gadm_table("ESP_4")
        prov = unary_union(g4[g4["NAME_2"].map(norm) == norm("Guipúzcoa")].geometry.values)
        return prov, gadm("ESP_4", "NAME_4", ["Donostia-San Sebastián"], NAME_2="Guipúzcoa"), "Gipuzkoa province (Territorio Historico de Gipuzkoa)"
    if city == "guadalajara":
        names = ["El Salto", "Guadalajara", "Ixtlahuacán de los Membrillos", "Juanacatlán", "San Pedro Tlaquepaque", "Tlajomulco de Zúñiga", "Tonalá", "Zapopan", "Zapotlanejo"]
        return gadm("MEX_2", "NAME_2", names, NAME_1="Jalisco"), gadm("MEX_2", "NAME_2", ["Guadalajara"], NAME_1="Jalisco"), \
            "Area Metropolitana de Guadalajara, Decreto 23021/LVIII/09 and 25400/LX/15 (9 municipalities)"
    if city == "hamburg":
        # GADM keeps the islands as separate parts; the previous outline joined them by a strip.
        real = gadm("DEU_2", "NAME_2", ["Hamburg"])
        old_muni = previous(city, "Hamburg")
        return unary_union([previous(city).difference(old_muni), real]), real, "Metropolregion Hamburg members (Hamburg + 20 districts and cities in 4 Laender)"
    if city == "san_francisco":
        msa = us_geom("core_based_statistical_area", "CA", "41860")
        sf = us_geom("place", "CA", "0667000")
        return msa, sf, "OMB San Francisco-Oakland-Berkeley CA metropolitan statistical area (CBSA 41860), pycensus geometry loader"
    if city == "shanghai":
        names = ["Shanghai", "Suzhou", "Wuxi", "Changzhou", "Nantong", "Ningbo", "Jiaxing", "Huzhou", "Zhoushan"]
        # Anhui also has a "Suzhou" (宿州): select Jiangsu's.
        official = unary_union([gadm("CHN_2", "NAME_2", [n for n in names if n != "Suzhou"]), gadm("CHN_2", "NAME_2", ["Suzhou"], NAME_1="Jiangsu")])
        return official, gadm("CHN_2", "NAME_2", ["Shanghai"]), "Shanghai Metropolitan Area (1+8) spatial coordination plan 2022: Shanghai, Suzhou, Wuxi, Changzhou, Nantong, Ningbo, Jiaxing, Huzhou, Zhoushan"
    if city == "taipei":
        return previous(city), gadm("TWN_2", "NAME_2", ["Taipei"]), "Taipei metropolitan area: Taipei, New Taipei, Keelung and Taoyuan"
    if city == "toronto":
        return previous(city), previous(city, "Toronto"), "Toronto census metropolitan area / Greater Toronto Area census subdivisions"
    raise KeyError(city)


def andorra_un_style() -> tuple[BaseGeometry, str]:
    """UN Degree of Urbanisation classes from the WorldPop 100 m grid (GHSL has no entry for Andorra).

    1 km grid (EPSG:3035); urban centre = 4-neighbour cells >= 1,500 inh/km2 with >= 50,000 inhabitants,
    urban cluster = >= 300/km2 and >= 5,000. Returns the capital's (geometry, class): the centre if it
    exists, else the cluster.
    """
    import numpy as np
    import rasterio
    from rasterio.warp import reproject
    from rasterio.warp import Resampling
    from rasterio import features
    from scipy import ndimage
    from shapely.geometry import shape
    import glob
    tif = glob.glob(str(CACHE / "worldpop" / "**" / "and_pop_2025_CN_100m_R2025A_v1.tif"), recursive=True)[0]
    with rasterio.open(tif) as src:
        res = 1000.0
        bounds = gpd.GeoSeries([gpd.GeoSeries.from_xy([1.40], [42.42], crs=4326).iloc[0], gpd.GeoSeries.from_xy([1.80], [42.66], crs=4326).iloc[0]], crs=4326).to_crs(3035).total_bounds
        x0, y0, x1, y1 = np.floor(bounds[0] / res) * res, np.floor(bounds[1] / res) * res, np.ceil(bounds[2] / res) * res, np.ceil(bounds[3] / res) * res
        w, h = int((x1 - x0) / res), int((y1 - y0) / res)
        tr = rasterio.transform.from_origin(x0, y1, res, res)
        pop = np.zeros((h, w), dtype="float64")
        reproject(rasterio.band(src, 1), pop, src_transform=src.transform, src_crs=src.crs, dst_transform=tr, dst_crs="EPSG:3035", resampling=Resampling.sum, dst_nodata=0)
    pop = np.nan_to_num(np.where(pop < 0, 0, pop))
    cap = gpd.GeoSeries.from_xy([1.5218], [42.5063], crs=4326).to_crs(3035).iloc[0]
    out = {}
    for name, dens, tot in (("centre", 1500, 50000), ("cluster", 300, 5000)):
        lab, n = ndimage.label(pop >= dens)
        r, c = rasterio.transform.rowcol(tr, cap.x, cap.y)
        k = lab[r, c]
        if k == 0:   # capital cell below the threshold: take a neighbouring cluster
            win = lab[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2]; k = win.max()
        total = pop[lab == k].sum() if k else 0
        print(f"   andorra {name}: cluster pop {total:,.0f} (needs {tot:,})")
        if k and total >= tot:
            polys = [shape(g) for g, v in features.shapes((lab == k).astype("uint8"), mask=(lab == k), transform=tr)]
            out[name] = gpd.GeoSeries([unary_union(polys)], crs=3035).to_crs(4326).iloc[0]
    geom = out.get("centre") or out["cluster"]
    return geom, ("urban centre" if "centre" in out else "urban cluster")


def un_areas(city: str) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """UN functional urban area and urban centre of a city."""
    pt = POINTS[city]
    if city == "andorra":
        geom, kind = andorra_un_style()
        core = gpd.GeoDataFrame({"name": [f"Andorra la Vella {kind}"]}, geometry=[geom], crs=4326)
        metro = gpd.GeoDataFrame({"name": ["Andorra (no UN functional area: whole country)"]}, geometry=[gadm("AND_1", "COUNTRY", ["Andorra"])], crs=4326)
        return metro, core
    metro = un.find(point=pt, kind="functional_urban_area", cache_dir=str(CACHE / "pycensus")).iloc[0:1]
    core = un.find(point=pt, kind="urban_centre", cache_dir=str(CACHE / "pycensus")).iloc[0:1]
    return metro, core


def exclude_palestine(geom: BaseGeometry) -> BaseGeometry:
    """Remove the Palestinian territories (Natural Earth PSX)."""
    shp = CACHE / "natural_earth" / "ne_10m_admin_0_countries.shp"
    if not shp.is_file():
        z = shp.with_suffix(".zip")
        fetch_file("https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries.zip", z)
        with zipfile.ZipFile(z) as archive:
            archive.extractall(shp.parent)
    ne = gpd.read_file(shp)
    return geom.difference(ne[ne["ADM0_A3"] == "PSX"].to_crs(4326).union_all())


def save(geom: BaseGeometry, path: Path, name: str, source: str) -> None:
    """Write a one-area GeoPackage without holes.

    Args:
        geom: Area in WGS84.
        path: Output file, replaced.
        name: Display name.
        source: Source text.
    """
    Path(path).unlink(missing_ok=True)   # else old layers stay the default
    gpd.GeoDataFrame({"name": [name], "source": [source]}, geometry=[hole_free(geom)], crs=4326).to_file(path, driver="GPKG")


#: display names of the areas when not the defaults
OFFICIAL_NAME = {"gipuzkoa": "Gipuzkoa"}
CITY_NAME = {"concepcion": "Concepción", "gipuzkoa": "Donostia", "guadalajara": "Guadalajara"}

def main() -> None:
    """Write (with --dry only report) the areas of the cities on the command line, default all."""
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dry = "--dry" in sys.argv
    for city in (args or list(POINTS)):
        d = ROOT / "additional_data" / city
        metro_off, muni, src = official(city)
        um, uc = un_areas(city)
        um_g, uc_g = um.geometry.iloc[0], uc.geometry.iloc[0]
        if city == "beerseba":
            metro_off, muni, um_g, uc_g = (exclude_palestine(x) for x in (metro_off, muni, um_g, uc_g))
        union = unary_union([metro_off, muni, um_g, uc_g])
        cur = gpd.read_file(d / "aoi.gpkg").to_crs(4326).union_all()
        a = lambda g: gpd.GeoSeries([g], crs=4326).to_crs(EQ).iloc[0].area / 1e6
        print(f"{city:14s} official metro {a(metro_off):8.0f} | municipality {a(muni):6.0f} | UN metro {a(um_g):7.0f} | UN core {a(uc_g):6.0f} | union {a(union):8.0f} | current aoi {a(cur):8.0f}"
              f" | union outside current {a(union.difference(cur)) / a(union):5.1%}", flush=True)
        if dry:
            gpd.GeoDataFrame({"name": [city]}, geometry=[union], crs=4326).to_file(TMP / f"union_{city}.gpkg", driver="GPKG")
            continue
        save(metro_off, d / "metro_official.gpkg", OFFICIAL_NAME.get(city, "Metro area"), src)
        save(muni, d / "municipality.gpkg", CITY_NAME.get(city, "Municipality"), "official municipality")
        if city == "andorra":   # no GHS-FUA / GHS-UCDB entry (andorra_un_style)
            save(um_g, d / "un_metro.gpkg", um["name"].iloc[0], "UN-style (no GHS-FUA entry for Andorra): whole country as the functional area")
            save(uc_g, d / "core.gpkg", uc["name"].iloc[0], "UN-style (no GHS-UCDB entry for Andorra): Degree of Urbanisation urban cluster (>=300 inh/km2, >=5,000 inh) from the WorldPop 1 km grid; the urban centre (>=1,500 inh/km2) holds 32,466 people, below the 50,000 minimum")
        else:
            save(um_g, d / "un_metro.gpkg", CITY_NAME.get(city, um["name"].iloc[0]), "UN Degree of Urbanisation: functional urban area (GHS-FUA R2019A)")
            save(uc_g, d / "core.gpkg", CITY_NAME.get(city, uc["name"].iloc[0]), "UN Degree of Urbanisation: urban centre (GHS-UCDB R2024A)")
        if "--keep-aoi" not in sys.argv:   # --keep-aoi: only the area outlines change
            save(union, d / "aoi.gpkg", f"{city} processing area", "union of metro_official, municipality, un_metro, core")


if __name__ == "__main__":
    main()
