"""Runs the provinces of Spain through the phases of ``studytools.country_run`` (pipeline, national, part, merge), memory-scheduled; finished provinces are skipped.

    python run_provinces.py all | <code> [<code> ...]
    python run_provinces.py pipeline 29      # one phase of one province; also part, merge, national
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "code"), str(HERE.parent / "tools")]


def route_attributes(folder: Path) -> None:
    """Route level and authority level of the routes of the province's feeds."""
    import pandas as pd
    from pyGTFSHandler.downloaders.spain.operators import with_feed_route_level

    r = pd.read_parquet(HERE / "data" / "gtfs_routes_agency.parquet")
    r = r[r["feed_id"].astype(str).isin({d.name for d in (folder / "gtfs").iterdir()})]
    with_feed_route_level(r)[["feed_id", "route_id", "route_level", "authority_level"]].to_parquet(folder / "route_attributes.parquet")


def main() -> None:
    """Runs the phases for the provinces on the command line."""
    from country_spec import SPAIN
    from studytools import country_run
    from studytools.inputs import require_additional_data

    require_additional_data(HERE)

    country_run.main(SPAIN, __file__, sys.argv[1:], iso3="ESP", worldpop="esp_pop_2025_CN_100m_R2025A_v1.tif", route_attributes=route_attributes, without_transit=("52",))   # Melilla: people but no transit stop


if __name__ == "__main__":
    main()
