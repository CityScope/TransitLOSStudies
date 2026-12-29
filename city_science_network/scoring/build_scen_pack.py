"""Scenario stop profiles of a city for its page, after ``run_scenarios.py``.

    python scoring/build_scen_pack.py <city> ...

``web/<city>/scen_pack.bin``: every headway x0.5. ``scen_goals.bin``: the goal searches of ``scoring/scenarios_{fit,literature}.json``."""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

from transitlos.access import city_net as CN
from transitlos.scenarios import pack

HERE = Path(__file__).resolve().parents[1]
GOALS = {"goal": "goal_classes", "share": "share_classes"}


def run(city: str) -> None:
    """Write the packs of one city."""
    d = HERE / city
    web = d / "web" / city
    net = CN.CityNet.load(d)
    routes = CN.route_table(net, d)
    index = {r["id"]: r["idx"] for r in routes}

    def profiles(factors: dict) -> object:
        """Stop profiles with a headway factor per route id."""
        f = np.ones(net.n_routes)
        for r, x in factors.items():
            f[index[r]] = x
        return net.with_factors(f)

    files = {"scen_pack.bin": {"dial": profiles({r: 0.5 for r in index})}, "scen_goals.bin": {}}
    for scoring in ("Fit", "Literature"):
        f = d / "scoring" / f"scenarios_{scoring.lower()}.json"
        found = json.loads(f.read_text())["scenarios"] if f.is_file() else {}
        files["scen_goals.bin"].update({f"{scoring}_{k}": profiles(found[n]["route_factors"]) for k, n in GOALS.items() if n in found})
    for name, profs in files.items():
        if profs:
            hdr = pack.write(web / name, profs)
            (web / f"{name}.gz").write_bytes(gzip.compress((web / name).read_bytes(), 9, mtime=0))
            print(f"{city}: {name} {hdr['names']} ({(web / name).stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        run(c)
