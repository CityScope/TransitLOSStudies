"""Correlation and Potential tabs of the all-cities page: each city and one common model on the cells of all: ``corr_all.json``;
the cells behind the Potential graph: ``pot_all.json``.

    python scoring/pooled_stats.py [city ...]

Reads ``results/stats_data.json`` (metro), ``results/census_metadata.json`` (resolution) and the column descriptions of ``map.html``. The common model uses columns
that at least three cities have at medium or high resolution, and compares every city only with itself."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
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


def _fine(df: pd.DataFrame, city: str) -> pd.DataFrame:
    """``df`` without the columns that are coarse in the city."""
    from transitlos.map.build.native_resolution import column_labels, fine_columns

    path = HERE / city / "results" / "census_metadata.json"
    labels = column_labels(json.loads(path.read_text(encoding="utf-8"))) if path.is_file() else None
    return df[fine_columns(df.columns, labels)]


def _slim(corr: dict | None) -> dict | None:
    """Keep the figures and the first 60 variables of a correlation."""
    if not corr:
        return None
    return {"n": corr.get("n"), "r2_density": corr.get("r2_density"), "r2_top": corr.get("r2_top"), "r2_top_local": corr.get("r2_top_local"),
            "variables": [{k: v.get(k) for k in KEEP} for v in (corr.get("variables") or [])[:60]]}


def _descriptions(city: str) -> dict:
    """The texts behind the info buttons of a city's page: ``{column: {name, source, level, description...}}``."""
    path = HERE / city / "map.html"
    mark = "window.__columnMeta = {"
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    at = text.find(mark)
    return json.JSONDecoder().raw_decode(text, at + len(mark) - 1)[0] if at >= 0 else {}


def _joined(col: str, metas: dict, names: dict) -> dict | None:
    """One description of a column for all cities; sources and levels that differ are listed by city."""
    have = {c: m[col] for c, m in metas.items() if col in m}
    if not have:
        return None
    out = dict(next((m for m in have.values() if m.get("description")), next(iter(have.values()))))
    for key in ("source", "level"):
        of: dict = {}
        for c, m in have.items():
            if m.get(key):
                of.setdefault(m[key], []).append(names.get(c, c))
        out[key] = next(iter(of)) if len(of) == 1 else "; ".join(f"{', '.join(cs)}: {v}" for v, cs in of.items())
    return out


def _cells(df: pd.DataFrame, field: str | None) -> dict:
    """The columns the Potential graph needs, rounded."""
    from transitlos.map.build import stats_payload

    fields = [field, *stats_payload.OWN_DENSITY.get(field, ()), stats_payload.BUFFER_FIELD]
    digits = {"level_of_service": 1, "unbuildable_share": 2, **{f: 0 for f in fields if f}, "population": 1}
    out: dict = {"h3_cell": df["h3_cell"].tolist()}
    for k, n in digits.items():
        if k in df:
            out[k] = [None if v != v else (int(v) if n == 0 else round(float(v), n)) for v in df[k].round(n)]
    return out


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
        ``{labels, sources, cells}``.
    """
    from transitlos.map.build import stats_payload

    out, frames, metas, names = [], {}, {}, names or {}
    for c in cities:
        df, own = _frame(c)
        if df is None:
            continue
        frames[c], metas[c] = df, _descriptions(c)
        out.append({"id": c, "name": names.get(c, c), "correlation": _slim(own["correlation"]), "equity_curve": own["equity_curve"]})
    if len(frames) >= 2:
        fine = {c: _fine(df, c) for c, df in frames.items()}
        count: dict = {}
        for df in fine.values():
            for k in df.columns:
                count[k] = count.get(k, 0) + 1
        cols = [k for k, n in count.items() if n >= min(min_cities, len(frames)) and k != "h3_cell"]
        if count.get(stats_payload.WORKPLACES_BUFFER_FIELD, 0) < len(frames):   # one model needs one density: with workplaces only where every city has them
            cols = [k for k in cols if not k.startswith("pop_workplaces_")]
        pooled = pd.concat([df.reindex(columns=["h3_cell"] + cols) for df in fine.values()], ignore_index=True)
        of_city = np.repeat(np.arange(len(fine)), [len(df) for df in fine.values()])
        fields = [k for k in cols if k not in ("level_of_service", "population", "area_m2")]
        corr = stats_payload.correlation_payload(pooled, fields, places=of_city)
        eq = stats_payload.equity_curve(pooled)
        out.insert(0, {"id": "all", "name": "All cities (common model)", "correlation": _slim(corr), "equity_curve": eq})
    try:
        from transitlos.map.build.fields import field_label
    except ImportError:
        field_label = lambda n: n   # noqa: E731
    shown = {s["id"]: [v["name"] for v in ((s["correlation"] or {}).get("variables") or [])] for s in out}
    for s in out:
        texts = {n: _joined(n, metas, names) if s["id"] == "all" else metas[s["id"]].get(n) for n in shown[s["id"]]}
        s["meta"] = {n: m for n, m in texts.items() if m}
    fields = {s["equity_curve"]["field"] for s in out if s["equity_curve"]}
    labels = {n: field_label(n) for n in sorted({n for v in shown.values() for n in v} | fields)}
    cells = {s["id"]: _cells(frames[s["id"]], (s["equity_curve"] or {}).get("field")) for s in out if s["id"] in frames}
    return _finite({"labels": labels, "sources": out, "cells": cells})


def write(cities: list, names: dict | None = None) -> dict:
    """Write ``corr_all.json`` and ``pot_all.json``; returns the first."""
    res = build(cities, names)
    cells = res.pop("cells")
    for name, data in (("corr_all.json", res), ("pot_all.json", cells)):
        (HERE / name).write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    return res


def main() -> None:
    """Write both files."""
    cities = sys.argv[1:] or [p.name for p in sorted(HERE.iterdir()) if (p / "results" / "stats_data.json").is_file()]
    names = {}
    try:
        names = {r["city"]: r.get("name", r["city"]) for r in json.loads((HERE / "scoring_all.json").read_text(encoding="utf-8")).get("table", [])}
    except Exception:
        pass
    res = write(cities, names)
    print({s["id"]: bool(s["correlation"]) and len(s["correlation"]["variables"]) for s in res["sources"]})


if __name__ == "__main__":
    main()
