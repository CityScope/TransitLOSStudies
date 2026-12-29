"""Scenarios of the Spanish network (``transitlos.country.scenarios``): twice the frequency, and the cheapest frequencies for LOS and transit share goals.

    python scenarios.py MAP_FOLDER [--map]      # solve with the lines of a built map and add them; --map: only add the last ones
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))

from country_spec import SPAIN  # noqa: E402


def solve(out: Path) -> None:
    """Solves the scenarios with the lines of the map ``out``."""
    from transitlos.country import scenarios

    results = HERE / "fit" / "results"
    curve = json.loads((results / "national_mapping.json").read_text())["Fit"]
    scenarios.compute(SPAIN, out, json.loads((results / "national.json").read_text()), curve, HERE / "data" / "national_fit" / "cells.parquet")


def main() -> None:
    """Command line."""
    from transitlos.country.scenarios import add_to_map

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    folder = next(Path(a) for a in sys.argv[1:] if not a.startswith("--"))
    if "--map" not in sys.argv:
        solve(folder)
    add_to_map(SPAIN, folder)


if __name__ == "__main__":
    main()
