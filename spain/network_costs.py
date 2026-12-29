"""Offer and value of the transit network of every municipality, into data/network_costs (put on the map by build_spain_map.py).

    python network_costs.py [--add-to DIR] [--workers N]     # --add-to: also into a built map

Run again after the feeds or their days change. Track position (tunnel, bridge, grade) from OpenStreetMap; prices are national.
"""
import argparse
import logging
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))
EXTRACTS = ("spain", "canary_islands")

def main() -> None:
    """Command line."""
    from country_spec import SPAIN
    from transitlos.country import network_costs

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--add-to")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    shutil.rmtree(network_costs.folder(SPAIN) / "feeds", ignore_errors=True)      # read from the old feeds
    t = network_costs.compute(SPAIN, [HERE.parent / "cache" / "osm" / f"{n}.osm.pbf" for n in EXTRACTS], a.workers)
    print(t.groupby("mode")[["vehicle_km", "route_km", "stops", "vehicles", "construction"]].sum().round(0))
    if a.add_to:
        network_costs.add_to_map(SPAIN, a.add_to)


if __name__ == "__main__":
    main()
