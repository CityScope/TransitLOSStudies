"""Baseline level of service of the cells under the buildings, in chunks.

    python scoring/build_building_base.py <city> [<city> ...]     # <city>/map_tiles/buildings/base/<res-7 parent>.bin.gz"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from transitlos.web import building_base

HERE = Path(__file__).resolve().parents[1]


def build(city: str) -> int:
    """Write the chunks of one city; returns their number."""
    files = [HERE / city / "results" / "map_inputs_checkpoint" / f"h3_res{r}.parquet" for r in (11, 10, 8)]
    d = pd.concat([pd.read_parquet(f, columns=["h3_cell", "level_of_service"]) for f in files if f.is_file()], ignore_index=True).dropna()
    return building_base.write(HERE / city / "map_tiles" / "buildings" / "base", d["h3_cell"].astype(str), d["level_of_service"])


if __name__ == "__main__":
    for c in sys.argv[1:]:
        print(c, build(c), "chunks")
