"""Where Spain cannot take housing: ``unbuildable_share`` in the hexagon tables of every province.

    python3 code/landuse.py [province ...]

Parks, water, forest and the coast come from the OpenStreetMap extracts, the protected areas from the ministry's inventory and Natura 2000 (``pygeofeatures.landuse.regions.spain.miteco``).
"""
import sys
from pathlib import Path

from country_spec import CACHE, SPAIN
from transitlos.country import landuse

FOLDER = CACHE / "derived" / "landuse_spain"
EXTRACTS = [CACHE / "osm" / f"{n}.osm.pbf" for n in ("spain", "canary_islands", "ceuta", "melilla")]


def files() -> list[Path]:
    """Area files of the extracts and of the protected areas, made when missing."""
    from pygeofeatures.landuse.regions.spain import miteco

    out = [landuse.extract_areas(p, FOLDER, with_protected=False) for p in EXTRACTS]
    registry = FOLDER / "protected.parquet"
    if not registry.is_file():
        landuse.keep(miteco.load(data_dir=str(CACHE / "miteco")), registry)
    return [*out, registry]


def main() -> None:
    """Writes the shares for the provinces on the command line."""
    landuse.write(SPAIN, files(), sys.argv[1:] or None)


if __name__ == "__main__":
    main()
