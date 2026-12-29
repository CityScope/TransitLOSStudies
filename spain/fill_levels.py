"""Every level of the Spain tables gets the same columns and the street metrics (``transitlos.country.columns.fill_levels``).

    python3 fill_levels.py [province ...]       # after the pipeline, before ``fit/apply_fit.py``; safe to repeat
"""
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
from country_spec import SPAIN, STREETS  # noqa: E402
from transitlos.country import columns  # noqa: E402

def main() -> None:
    """Fills the levels of the provinces on the command line."""
    with ProcessPoolExecutor(int(os.environ.get("SPAIN_PARALLEL", "3"))) as ex:
        for line in ex.map(columns.fill_levels, itertools.repeat(SPAIN), SPAIN.finished(sys.argv[1:]), itertools.repeat(STREETS)):
            print(line, flush=True)


if __name__ == "__main__":
    main()
