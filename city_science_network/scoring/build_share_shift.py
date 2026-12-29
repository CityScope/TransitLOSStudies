"""Shift of the transit share of the statistics rows by their unit's density and census: ``web/<city>/share_shift.json``.

    python scoring/build_share_shift.py <city> [<city> ...]     # after bake_stats.py, build_city_web.py and run_scenarios.py

``{"cells": {h3: shift}, "near": {res-7 h3: shift}, "links": {scoring: level-to-share relation}}``: people-weighted means; zeros left out."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]


def links(city: str, metro: dict, shift: dict) -> dict:
    """Level-to-share relation per scoring, with the slope that gives all metro residents the Ranking tab's share.

    Args:
        city: City folder name.
        metro: Statistics of the metro area.
        shift: ``{h3 cell: shift of the log-odds}``.

    Returns:
        ``{scoring: {slope, base}}``.
    """
    from transitlos.scoring.share_link import match_mean

    off, people, out = np.array([shift.get(c, 0.0) for c in metro["h3_cell"]]), np.array(metro["population"], float), {}
    for name, key, col in (("Fit", "fit", "level_of_service"), ("Literature", "literature", "level_of_service_literature")):
        f = HERE / city / "scoring" / f"scenarios_{key}.json"
        d = json.loads(f.read_text()) if f.is_file() else {}
        target = (((d.get("scenarios") or {}).get("base") or {}).get("areas", {}).get("metro") or {}).get("share")
        if not d.get("link") or target is None or col not in metro:
            continue
        link, score = {k: d["link"][k] for k in ("slope", "base")}, np.array(metro[col], float)
        out[name] = match_mean(score, people, link, target, off)
    return out


def run(city: str) -> int:
    """Write the shifts of one city; returns the rows with one."""
    from geohierarchy.h3_vector import parent_rows, parents

    import bake_city
    web = HERE / city / "web" / city
    ids, pop, _ = bake_city.scores(city)
    off = np.fromfile(web / "cell_off.bin", dtype="<f4").astype(float)
    w = np.where(pop > 0, pop, 1e-6)

    def means(ix: np.ndarray, n: int) -> np.ndarray:
        """People-weighted mean shift per group ``ix`` of ``n`` groups."""
        ok = ix >= 0
        return np.bincount(ix[ok], (w * off)[ok], n) / np.maximum(np.bincount(ix[ok], w[ok], n), 1e-12)

    stats = json.loads((HERE / city / "results" / "stats_data.json").read_text(encoding="utf-8"))
    rows = sorted({c for a in stats.values() for c in a["h3_cell"]})
    c7, at = np.unique(parents(ids.astype(np.uint64), 7), return_inverse=True)
    keep = lambda names, v: {k: round(float(x), 3) for k, x in zip(names, v) if abs(x) >= 5e-4}  # noqa: E731
    out = {"cells": keep(rows, means(parent_rows(rows, ids), len(rows))), "near": keep([format(int(c), "x") for c in c7], means(at, len(c7)))}
    # a known row without a shift must not take that of its surroundings
    out["cells"].update({c: 0 for c in rows if c not in out["cells"]} if out["near"] else {})
    out["links"] = links(city, stats["metro"], out["cells"])
    (web / "share_shift.json").write_text(json.dumps(out, separators=(",", ":")))
    return len(out["cells"])


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    for c in sys.argv[1:]:
        print(c, run(c), "rows with a shift", flush=True)
