"""The data of the national fit in ``data/national_fit`` (``transitlos.country.fit_data``; needs the results, ``results/outcomes.parquet`` and ``scoring`` of the provinces).

    python3 fit/national_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "code"))
OUT = HERE / "data" / "national_fit"


def main(out: Path = OUT) -> None:
    """Writes the fit data into ``out``."""
    from country_spec import CACHE, SPAIN
    from pycensus.transport.mobility.regions.spain import transit_share
    from transitlos.country import fit_data

    census = list(fit_data.CENSUS)
    census.insert(census.index("unemployment_rate"), "ine_dwellings_secondary_or_empty_share")
    fit_data.write(SPAIN, out, {x.name: (x.polygons.to_crs(4326), x.column) for x in transit_share.layers(measure="transit_motorized")}, census,
                   pbf=CACHE / "osm" / "spain.osm.pbf", cache_dir=CACHE)


if __name__ == "__main__":
    main()
