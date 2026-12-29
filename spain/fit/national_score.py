"""The national Spain score (``fit/results/national.json``) on the cells and stops of every province, with :mod:`transitlos.country.share_model`.

    python3 fit/national_score.py preset               # -> fit/results/national_preset.json (the browser's scoring, ``transitlos.scoring.params.ScoreParams``)
    python3 fit/national_score.py cells                # -> provinces/<code>/scoring/fit_cells_national.parquet, the input of ``apply_fit.py national``, and fit/results/national_mapping.json
    python3 fit/national_score.py stops                # -> provinces/<code>/results/stops_fit.parquet
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "code"), *(str(HERE.parents[1] / p / "src") for p in ("transitLOS", "geohierarchy"))]

from country_spec import SPAIN  # noqa: E402
from transitlos.country import share_model  # noqa: E402

RESULTS, CELLS = HERE / "fit" / "results", HERE / "data" / "national_fit" / "cells.parquet"


def load() -> dict:
    """The national fit."""
    return json.loads((RESULTS / "national.json").read_text())


def main(step: str) -> None:
    """Runs one step: ``preset``, ``cells`` or ``stops``."""
    fit = load()
    if step == "preset":
        (RESULTS / "national_preset.json").write_text(json.dumps([share_model.preset(fit)]))
    elif step == "cells":
        (RESULTS / "national_mapping.json").write_text(json.dumps(share_model.score_cells(SPAIN, fit, CELLS), indent=1))
    else:
        share_model.score_stops(SPAIN, fit)


if __name__ == "__main__":
    main(sys.argv[1])
