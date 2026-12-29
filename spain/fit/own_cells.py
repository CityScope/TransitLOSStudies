"""Res-11 cells whose centre lies in each province (``transitlos.country.fit_data.write_own_cells``).

    python3 fit/own_cells.py [province ...]     # writes provinces/<code>/scoring/own_cells.parquet
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from country_spec import SPAIN  # noqa: E402
from transitlos.country.fit_data import write_own_cells  # noqa: E402

def main() -> None:
    """Writes the cells of the provinces on the command line."""
    write_own_cells(SPAIN, sys.argv[1:])


if __name__ == "__main__":
    main()
