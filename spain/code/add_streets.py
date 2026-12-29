"""Street-network columns of every Spanish province's cell table (``transitlos.country.streets``).

    python3 spain/code/add_streets.py [province ...]
"""
import sys

import pandas as pd
from country_spec import SPAIN, STREETS
from transitlos.country import streets

def main() -> None:
    """Writes the columns for the provinces on the command line."""
    streets.write(SPAIN, pd.read_parquet(STREETS), sys.argv[1:])


if __name__ == "__main__":
    main()
