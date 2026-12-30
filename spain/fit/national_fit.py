"""The fit of Spain (:mod:`transitlos.fit.national`): its own curves and one relation between level of service and transit share, on every survey unit of the country (GPU, some minutes).

    TORCH_PYTHON fit/national_fit.py            # -> fit/results/national.json (the model), fit/results/national_units.npz (held-out predictions, the R2 table of the map)
    TORCH_PYTHON fit/national_fit.py invented   # -> fit/results/invented.txt: how well the fit finds invented curves on the same services; widens the bands to hold 90 % of them

Data: the cells of ``fit/national_data.py``, on which ``fit/unit_rules.py`` has put their unit's observed share and weight.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE.parents[1] / p / "src") for p in ("transitLOS", "geohierarchy")]

from transitlos.fit import national, invented  # noqa: E402

DATA, RESULTS = HERE / "data" / "national_fit", HERE / "fit" / "results"
NAME = "Score 2026-12: fitted to transit use in Spain's provinces"

def main() -> None:
    """Runs the fit or, with ``invented``, the recovery test."""
    fit, table = RESULTS / "national.json", RESULTS / "invented.txt"
    if sys.argv[1:] == ["invented"]:
        national.invented(DATA, table, cap=json.loads(fit.read_text())["curves"]["top"])
    else:
        national.run(DATA, RESULTS, NAME)
    if table.is_file():
        fit.write_text(json.dumps(invented.widened(json.loads(fit.read_text()), table.read_text()), indent=1))


if __name__ == "__main__":
    main()
