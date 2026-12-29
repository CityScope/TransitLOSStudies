"""Write the Fit and Literature scorings of the city maps to ``scoring/presets/city_score.json`` (Fit first).

    python scoring/build_presets.py

Fit: curves of ``results/cities_fit.json`` with their band, scaled so the mean level of service of the cities is their mean transit share / 0.9.
Literature: ``transitlos.scoring.params.DEFAULT``."""
from __future__ import annotations

import json
from pathlib import Path

from transitlos.country import share_model
from transitlos.scoring import params as sc
from transitlos.scoring.curve_specs import with_specs

HERE = Path(__file__).resolve().parents[1]


def write(fitted: dict) -> list:
    """Write the presets of a fit; returns them."""
    fit = share_model.preset({"name": "Fit", **fitted})
    named = with_specs(sc.ScoreParams.from_json(json.dumps(fit["params"])), fit["custom"])
    out = [{"name": "Fit", "params": json.loads(named.to_json()), "band": fit["band"], "gamma": 1.0}, {"name": "Literature", "params": json.loads(sc.DEFAULT.to_json()), "gamma": 1.0}]
    (HERE / "scoring" / "presets" / "city_score.json").write_text(json.dumps(out))
    return out


def main() -> None:
    """Write the presets with the scale of the cities."""
    import share_models

    fitted = json.loads((HERE / "scoring" / "results" / "cities_fit.json").read_text())
    write(fitted)
    k = round(share_models.scale(), 4)
    out = write({**fitted, "curves": {**fitted["curves"], "scale": k}})
    print("presets written:", [p["name"] for p in out], "scale", k)


if __name__ == "__main__":
    main()
