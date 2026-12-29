"""Fit the curves of the city score to the neighbourhoods of the cities (GPU, minutes).

    python scoring/build_cities_data.py
    $TORCH_PYTHON scoring/cities_fit.py            # results/cities_fit.json, city_models.json
    $TORCH_PYTHON scoring/cities_fit.py invented   # results/invented.txt (recovery of invented curves); widens the bands to hold 90 %"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE.parents[1] / p / "src") for p in ("transitLOS", "geohierarchy")]

from transitlos.fit import cities, invented  # noqa: E402

DATA, RESULTS = HERE / "data" / "cities_fit", HERE / "scoring" / "results"

def main() -> None:
    """Run the fit, or the invented-curve test."""
    fit, table = RESULTS / "cities_fit.json", RESULTS / "invented.txt"
    if sys.argv[1:] == ["invented"]:
        cities.invented(DATA, table)
    else:
        cities.run(DATA, RESULTS / "cities_fit.json", RESULTS / "city_models.json")
    if table.is_file():
        fit.write_text(json.dumps(invented.widened(json.loads(fit.read_text()), table.read_text()), indent=1))


if __name__ == "__main__":
    main()
