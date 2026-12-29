"""Choose the census columns of every custom pack (live R2 of the Custom scoring): ``scoring/custom_columns.json``.

    python scoring/custom_columns.py

The ``N`` columns most often among the ``TOP`` of any city, scoring, scenario and area; only columns in at least ``MIN_CITIES`` cities."""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
CITIES = ["andorra", "beerseba", "boston", "concepcion", "gipuzkoa", "guadalajara", "hamburg", "san_francisco", "shanghai", "taipei", "toronto"]
N, MIN_CITIES, TOP = 30, 4, 10


def _names(city: str) -> set:
    """Columns of a city's page."""
    m = re.search(r'window\.__columnMeta\s*=\s*(\{.*?\});', (HERE / city / "index.html").read_text(encoding="utf-8"), re.S)
    return set(json.loads(m.group(1))) if m else set()


def _count(x: object, out: collections.Counter) -> None:
    """Count the top variables of every correlation result nested in ``x``."""
    if isinstance(x, dict):
        if isinstance(x.get("variables"), list):
            for v in x["variables"][:TOP]:
                out[v["name"]] += 1
        else:
            for v in x.values():
                _count(v, out)


def main() -> None:
    """Count the columns and write the file."""
    have, counts = collections.Counter(), collections.Counter()
    for c in CITIES:
        have.update(_names(c))
        for f in ("stats_scoring.json", "stats_scenarios.json"):
            p = HERE / c / "web" / c / f
            if p.is_file():
                _count(json.loads(p.read_text()), counts)
    ok = [(n, k) for n, k in counts.most_common() if have[n] >= MIN_CITIES]
    cols = [n for n, _ in ok[:N]]
    (HERE / "scoring" / "custom_columns.json").write_text(json.dumps({"columns": cols, "counts": {n: counts[n] for n in cols}, "cities": {n: have[n] for n in cols}}, indent=1))
    print(len(counts), "columns counted;", len(ok), "in >=", MIN_CITIES, "cities;", cols)


if __name__ == "__main__":
    main()
