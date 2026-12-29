"""The cities of the city study: one `CityConfig` (see `studytools.config`) per city folder."""

from __future__ import annotations

import dataclasses

from studytools.config import CityConfig
from studytools.config import _census_supported  # noqa: F401  (re-export)
from studytools.params import GLOBAL_PARAMS


CITY_CONFIGS: dict[str, CityConfig] = {
    "boston": CityConfig(
        key="boston",
        display_name="Boston",
        geocode_name="Boston, Massachusetts, USA",
        country="USA",
        # The Boston CBSA covers MA and NH.
        census_states=("MA", "NH"),
        pbf_filename="us_massachusetts.osm.pbf",
        worldpop_filename="usa_pop_2025_CN_100m_R2025A_v1.tif",
    ),
    "san_francisco": CityConfig(
        key="san_francisco",
        display_name="San Francisco",
        geocode_name="San Francisco, California, USA",
        country="USA",
        census_states=("CA",),
        pbf_filename="northern_california.osm.pbf",
        worldpop_filename="usa_pop_2025_CN_100m_R2025A_v1.tif",
        # Feeds' calendars are stale by different amounts: score each feed on its own auto-picked date.
        stops_per_feed=True,
    ),
    "guadalajara": CityConfig(
        key="guadalajara",
        display_name="Guadalajara",
        geocode_name="Guadalajara, Jalisco, Mexico",
        country="MEX",
        census_states=None,
        pbf_filename="mexico.osm.pbf",
        worldpop_filename="mex_pop_2025_CN_100m_R2025A_v1.tif",
    ),
    "gipuzkoa": CityConfig(
        key="gipuzkoa",
        display_name="Gipuzkoa",
        # Core city only: "Gipuzkoa" would resolve the whole province (the metro AOI).
        geocode_name="San Sebastián, Gipuzkoa, Spain",
        country="ESP",
        census_states=None,
        pbf_filename="spain_paisvasco.osm.pbf",
        worldpop_filename="esp_pop_2025_CN_100m_R2025A_v1.tif",
        # Census from Spain/INE (sections); the Euskadi module has only municipal figures.
        stops_per_feed=True,
    ),
    "toronto": CityConfig(
        key="toronto",
        display_name="Toronto",
        geocode_name="Toronto, Ontario, Canada",
        country="CAN",
        census_states=None,
        pbf_filename="canada_ontario.osm.pbf",
        worldpop_filename="can_pop_2025_CN_100m_R2025A_v1.tif",
    ),
    "andorra": CityConfig(
        key="andorra",
        display_name="Andorra",
        # The capital: used for the core split (the AOI is the whole country).
        geocode_name="Andorra la Vella, Andorra",
        country="AND",
        census_states=None,
        pbf_filename="andorra.osm.pbf",
        worldpop_filename="and_pop_2025_CN_100m_R2025A_v1.tif",
    ),
    "hamburg": CityConfig(
        key="hamburg",
        display_name="Hamburg",
        geocode_name="Hamburg, Germany",
        country="DEU",
        census_states=None,
        pbf_filename="germany.osm.pbf",
        worldpop_filename="deu_pop_2025_CN_100m_R2025A_v1.tif",
    ),
    "taipei": CityConfig(
        key="taipei",
        display_name="Taipei",
        # Core city only. "Taipei City, Taiwan" returns no administrative boundary on Nominatim.
        geocode_name="Taipei, Taiwan",
        country="TWN",
        census_states=None,
        pbf_filename="taiwan.osm.pbf",
        worldpop_filename="twn_pop_2025_CN_100m_R2025A_v1.tif",
        # The two feeds' calendars barely overlap.
        stops_per_feed=True,
    ),
    "shanghai": CityConfig(
        key="shanghai",
        display_name="Shanghai",
        # Core city only; the metro AOI is in aoi.gpkg.
        geocode_name="Shanghai, China",
        country="CHN",
        census_states=None,
        pbf_filename="china.osm.pbf",
        worldpop_filename="chn_pop_2025_CN_100m_R2025A_v1.tif",
    ),
    "beerseba": CityConfig(
        key="beerseba",
        display_name="Beersheba",
        geocode_name="Beersheba, Israel",
        country="ISR",
        census_states=None,
        pbf_filename="israel_and_palestine.osm.pbf",
        worldpop_filename="isr_pop_2025_CN_100m_R2025A_v1.tif",
        # CBS covers about half the AOI; WorldPop fills the empty cells.
        census_worldpop_gapfill=True,
        exclude_cells_touching_country_border=True,
        border_country_geocode_name="Israel",
    ),
    "concepcion": CityConfig(
        key="concepcion",
        display_name="Concepción",
        # The comuna alone, for the core split.
        geocode_name="Concepción, Bío Bío, Chile",
        country="CHL",
        census_states=None,
        pbf_filename="chile.osm.pbf",
        worldpop_filename="chl_pop_2025_CN_100m_R2025A_v1.tif",
    ),
}


# Keep built cells without census population: the maps show GBA over/underestimation.
CITY_CONFIGS = {k: dataclasses.replace(v, keep_cells_without_people=True, track_alignment=True) for k, v in CITY_CONFIGS.items()}

# Large areas: isochrones in res-4 chunks, with a margin of the longest walk.
_CHUNKED = dataclasses.replace(GLOBAL_PARAMS, isochrone_chunk_h3_resolution=4, isochrone_chunk_buffer_m=2000.0)
CITY_PARAMS = {
    "boston": _CHUNKED,
    "hamburg": _CHUNKED,
    "toronto": _CHUNKED,
    # Resolution 11 (25.7M cells) exceeds 29 GB as one frame; 10 (3.7M cells) peaks at 7.5 GB.
    "shanghai": dataclasses.replace(GLOBAL_PARAMS, h3_resolution=10, map_h3_resolutions=(5, 7, 9, 10)),
}
# Every tile worker copies the parent's memory: fewer for the large cities (4 otherwise).
TILE_WORKERS = {"boston": 1, "concepcion": 2, "hamburg": 2, "shanghai": 1}
