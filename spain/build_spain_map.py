"""The national Spain map: one MapLibre page from the province results (``transitlos.country``), written to ``map_out/``.

    python build_spain_map.py [province ...] [--out DIR] [--finish]

No province: every finished one. ``--finish``: only the steps after tiles, statistics and page.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("FANCYMAPS_MAX_NATIVE_TILE_ZOOM", "14")   # country scale: MapLibre overzooms past z14
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))

import numpy as np  # noqa: E402
from country_spec import SPAIN  # noqa: E402

RESULTS = HERE / "fit" / "results"
MODELS = {"none": ("density", "census"), "Fit": ("los", "density", "census"), "Literature": ("los", "density", "census")}


def presets() -> list[dict]:
    """The two baked scorings: the national fit and the literature one, each with its share mapping."""
    from transitlos.scoring import params as sp

    fit = json.loads((RESULTS / "national_preset.json").read_text())[0]
    share = json.loads((RESULTS / "national_mapping.json").read_text())
    return [{"name": "Fit", "params": fit["params"], "custom": fit["custom"], "band": fit["band"], "share_mapping": share["Fit"]}, {"name": "Literature", "params": json.loads(sp.DEFAULT.to_json()), "share_mapping": share["Literature"]}]


def design(html_path: str | Path) -> None:
    """Adds the look, the cards and the R2 table of the city pages."""
    from transitlos.country import packs, page

    rows = page.r2_rows(SPAIN, np.load(RESULTS / "national_units.npz"), MODELS, "ES", "Spain")
    page.r2_table(Path(html_path).parent, rows, {})
    page.write(html_path, page.config(SPAIN, points=True, share_year=packs.share_years(SPAIN)))


def build(codes: list[str], out: Path, finish: bool = False) -> str:
    """Builds the map and adds the scenarios.

    Args:
        codes: Province codes.
        out: Map folder.
        finish: Only run what follows the tiles, statistics and page.

    Returns:
        Path of the page.
    """
    from fancymaps.tiles import units as unit_tiles
    from transitlos.country import build as country, share_pack
    from transitlos.country.scenarios import add_to_map as add_scenarios

    import scenarios
    import survey_shares

    def shares(out_dir: Path) -> None:
        """Writes the share pack of the page."""
        return share_pack.build(SPAIN, out_dir, json.loads((RESULTS / "national.json").read_text()), HERE / "data" / "national_fit" / "cells.parquet")

    steps = {"tag": "national", "ranking": survey_shares.add, "after_scoring": (shares, survey_shares.points), "design": design}
    html = country.finish(SPAIN, out, presets(), **steps) if finish else country.build(SPAIN, codes, out, presets(), unit_tiles.make_writers, **steps)
    scenarios.solve(out)
    add_scenarios(SPAIN, out)
    return html


def main() -> None:
    """Command line."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("codes", nargs="*")
    ap.add_argument("--out", default=str(HERE / "map_out"))
    ap.add_argument("--finish", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    build(SPAIN.finished(a.codes or None), Path(a.out), a.finish)


if __name__ == "__main__":
    main()
