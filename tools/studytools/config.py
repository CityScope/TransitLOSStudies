"""Static configuration of one study area (`CityConfig`): name, country, census source, OSM extract, WorldPop raster."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Optional, Sequence


# ISO3 -> pycensus module name (a wrong name fails silently with `uses_census=False`); no China module
_ISO3_TO_PYCENSUS_MODULE: dict[str, str] = {
    "USA": "us_census",
    "MEX": "inegi",
    "ESP": "ine",
    "DEU": "destatis",
    "ISR": "cbs",
    "CAN": "statcan",
    "AND": "estadisticaad",
    "TWN": "moi",
    "CHL": "ine_chile",
}
# a city's `census_module` name -> the pycensus client module
_CENSUS_MODULE_ALIASES: dict[str, str] = {"euskadi": "eustat"}


def _census_supported(country: str, census_module: str | None = None) -> bool:
    """Whether pycensus has census loaders for `country`, or for `census_module` when given (a sub-national source).

    Args:
        country: ISO3 code.
        census_module: Module name that overrides the country's.

    Returns:
        True if the module exists. WorldPop does not count.
    """
    module_name = census_module if census_module is not None else _ISO3_TO_PYCENSUS_MODULE.get(country)
    module_name = _CENSUS_MODULE_ALIASES.get(module_name, module_name)
    if module_name is None:
        return False
    try:
        importlib.import_module(f"pycensus.clients.{module_name}")
    except ImportError:
        return False
    return True


@dataclass(frozen=True)
class CityConfig:
    """Static facts about one study area.

    Attributes:
        key: Folder and city key.
        display_name: Name in figures and titles.
        geocode_name: Query for the non-US core boundary.
        country: ISO3 code; drives `uses_census`.
        census_states: US states passed to the pycensus loaders; None elsewhere.
        pbf_filename: OSM extract covering the area.
        worldpop_filename: WorldPop raster of the country.
        census_module: Regional census source that replaces the country's (e.g. "euskadi").
    """

    key: str
    display_name: str
    geocode_name: str
    country: str
    census_states: Optional[Sequence[str]]
    pbf_filename: str
    worldpop_filename: str
    census_module: Optional[str] = None
    # score each `gtfs/` subfolder on its own date, then concatenate: only when the calendars do not overlap
    stops_per_feed: bool = False
    # False: keep every street of the area, not only the largest connected component per polygon
    street_crop_connected: bool = True
    # True: network costs use the tracks of the street extract (tunnel, bridge, grade)
    track_alignment: bool = False
    # cells without census population get `worldpop_` age/sex layers, never renamed to census columns
    census_worldpop_gapfill: bool = False
    # GlobalBuildingAtlas: building metrics and a population source from built floor area
    gba_buildings: bool = True
    goals: tuple | None = None   # level-of-service goals of five density classes, lowest first; None = transitlos defaults
    # False: no WorldPop columns in the results; WorldPop only distributes people inside census units
    worldpop_layers: bool = True
    # census source families not downloaded (USA: "acs5", "religion", "housing_history", "elections", "lodes")
    census_skip: tuple[str, ...] = ()
    # False: a cell exists only with residents or workplaces; True: cells near a street stay (GBA over/under maps)
    keep_cells_without_people: bool = False
    # True: only the finest H3 resolution and census level, no street or development layers
    map_finest_only: bool = False
    # True: drop (not clip) cells that intersect the border of `border_country_geocode_name`
    exclude_cells_touching_country_border: bool = False
    # Nominatim query of that country; set it whenever the option above is True
    border_country_geocode_name: str | None = None

    @property
    def uses_census(self) -> bool:
        """Whether pycensus loaders exist for this area (else WorldPop and an OSM boundary)."""
        return _census_supported(self.country, self.census_module)
