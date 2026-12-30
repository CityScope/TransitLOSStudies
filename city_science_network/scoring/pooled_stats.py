"""Correlation and Potential tabs of the all-cities page: each city and one common model on the cells of all: ``corr_all.json``.

    python scoring/pooled_stats.py [city ...]

Reads ``results/stats_data.json`` (metro); the common model uses columns of at least three cities."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
KEEP = ("name", "gain", "influence", "local_influence", "local_positive", "slope", "cover")


def _frame(city: str) -> tuple:
    """Metro cells of a city and its own correlation and curve; (None, None) without data."""
    path = HERE / city / "results" / "stats_data.json"
    if not path.is_file():
        return None, None
    data = json.loads(path.read_text(encoding="utf-8"))
    area = data.get("metro") or next((v for v in data.values() if isinstance(v, dict) and "h3_cell" in v), None)
    if not area:
        return None, None
    n = len(area["h3_cell"])
    df = pd.DataFrame({k: v for k, v in area.items() if isinstance(v, list) and len(v) == n and k != "h3_cell"})
    df.insert(0, "h3_cell", area["h3_cell"])
    num = df.drop(columns="h3_cell").apply(pd.to_numeric, errors="coerce").astype("float32")
    df = pd.concat([df[["h3_cell"]], num], axis=1)
    return df, {"correlation": area.get("correlation"), "equity_curve": area.get("equity_curve")}


def _slim(corr: dict | None) -> dict | None:
    """Keep the figures and the first 60 variables of a correlation."""
    if not corr:
        return None
    return {"n": corr.get("n"), "r2_density": corr.get("r2_density"), "r2_top": corr.get("r2_top"), "r2_top_local": corr.get("r2_top_local"),
            "variables": [{k: v.get(k) for k in KEEP} for v in (corr.get("variables") or [])[:60]]}


def _finite(x: object) -> object:
    """Replace NaN and infinity with None in nested dicts and lists."""
    import math

    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def build(cities: list, names: dict | None = None, min_cities: int = 3) -> dict:
    """Payload of ``corr_all.json``.

    Args:
        cities: City folder names.
        names: ``{city: shown name}``.
        min_cities: Cities a column needs to enter the common model.

    Returns:
        ``{labels, sources}``.
    """
    from transitlos.map.build import stats_payload

    out, frames = [], {}
    for c in cities:
        df, own = _frame(c)
        if df is None:
            continue
        frames[c] = df
        out.append({"id": c, "name": (names or {}).get(c, c), "correlation": _slim(own["correlation"]), "equity_curve": own["equity_curve"]})
    if len(frames) >= 2:
        count: dict = {}
        for df in frames.values():
            for k in df.columns:
                count[k] = count.get(k, 0) + 1
        cols = [k for k, n in count.items() if n >= min(min_cities, len(frames)) and k != "h3_cell"]
        if count.get(stats_payload.WORKPLACES_BUFFER_FIELD, 0) < len(frames):   # one model needs one density: with workplaces only where every city has them
            cols = [k for k in cols if not k.startswith("pop_workplaces_")]
        pooled = pd.concat([df.reindex(columns=["h3_cell"] + cols) for df in frames.values()], ignore_index=True)
        fields = [k for k in cols if k not in ("level_of_service", "population", "area_m2")]
        corr = stats_payload.correlation_payload(pooled, fields)
        eq = stats_payload.equity_curve(pooled)
        out.insert(0, {"id": "all", "name": "All cities (common model)", "correlation": _slim(corr), "equity_curve": eq})
    try:
        from transitlos.map.build.fields import field_label
    except ImportError:
        field_label = lambda n: n   # noqa: E731
    names = sorted({v["name"] for s in out for v in ((s["correlation"] or {}).get("variables") or [])})
    return _finite({"labels": {n: field_label(n) for n in names}, "sources": out})


def main() -> None:
    """Write ``corr_all.json``."""
    cities = sys.argv[1:] or [p.name for p in sorted(HERE.iterdir()) if (p / "results" / "stats_data.json").is_file()]
    names = {}
    try:
        names = {r["city"]: r.get("name", r["city"]) for r in json.loads((HERE / "scoring_all.json").read_text(encoding="utf-8")).get("table", [])}
    except Exception:
        pass
    res = build(cities, names)
    (HERE / "corr_all.json").write_text(json.dumps(res, separators=(",", ":")), encoding="utf-8")
    print({s["id"]: bool(s["correlation"]) and len(s["correlation"]["variables"]) for s in res["sources"]})


if __name__ == "__main__":
    main()
