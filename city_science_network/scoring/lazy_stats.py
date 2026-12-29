"""City entry of ``transitlos.map.lazy_stats``.

    python scoring/lazy_stats.py CITY [CITY ...]"""
from __future__ import annotations

import sys
from pathlib import Path

from transitlos.map.lazy_stats import run_dir

HERE = Path(__file__).resolve().parent.parent


def run(city: str) -> None:
    """Split the statistics files of one city."""
    run_dir(HERE / city / "results", city)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        run(c)
