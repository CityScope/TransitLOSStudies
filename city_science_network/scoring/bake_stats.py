"""Write a city's statistics files as a sample of its cells with the baked scores of every preset.

    python scoring/bake_stats.py <city>        # also run by bake_city.py --write

Reads ``<city>/results/stats_data.json``; writes ``stats_data.{json,js}`` and ``stats_<area>.js``. A score is the people-weighted mean of the pack cells in each stats cell."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from geohierarchy.h3_vector import parent_rows

if TYPE_CHECKING:
    import pandas as pd

HERE = Path(__file__).resolve().parents[1]
COARSE_ZOOM = 11     # census levels up to this zoom; also in potflags.js
MAX_MARKERS = 500_000


def aggregate(cells: list, ids: np.ndarray, pop: np.ndarray, los: dict, columns: dict) -> dict:
    """Score of every stats cell from the pack cells.

    Args:
        cells: Stats cell ids.
        ids: Pack cell ids (resolution >= the stats cells').
        pop: People per pack cell.
        los: ``{preset: score per pack cell}``, 0-100.
        columns: ``{preset: column name}``.

    Returns:
        ``{column: score per stats cell}``; 0 for a cell without pack cells.
    """
    ix = parent_rows(cells, ids)
    w, ok = np.where(pop > 0, pop, 1e-6), ix >= 0
    den = np.bincount(ix[ok], w[ok], len(cells))
    out = {}
    for name, col in columns.items():
        if name in los:
            num = np.bincount(ix[ok], (w * los[name])[ok], len(cells))
            out[col] = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
    return out


def refit(a: dict, labels: dict | None = None) -> None:
    """Recompute an area's density curves and census correlations from its current scores; ``labels``: resolution label of the columns."""
    import pandas as pd
    from transitlos.map.build import stats_payload

    n = len(a["h3_cell"])
    df = pd.DataFrame({k: v for k, v in a.items() if isinstance(v, list) and len(v) == n})
    fields = [k for k in df if k != "h3_cell" and pd.api.types.is_numeric_dtype(df[k])]
    for key, v in (("equity_curve", stats_payload.equity_curve(df)), ("correlation", stats_payload.correlation_payload(df, fields, labels))):
        a.pop(key, None)
        if v is not None:
            a[key] = v


def _dump(x: object) -> str:
    """Compact strict JSON."""
    return json.dumps(x, separators=(",", ":"), allow_nan=False)


def full_file(city: str) -> Path:
    """``results/stats_full.json`` (every cell), refreshed from ``stats_data.json`` when a map build made that one newer."""
    res = HERE / city / "results"
    pub, src = res / "stats_data.json", res / "stats_full.json"
    if pub.is_file() and (not src.is_file() or pub.stat().st_mtime > src.stat().st_mtime + 1):
        shutil.copy2(pub, src)
    return src


def _sample_areas(res: Path, data: dict, ids: np.ndarray, pop: np.ndarray, los: dict, columns: dict) -> tuple:
    """Score and sample every area of ``data``.

    Args:
        res: The city's results folder.
        data: Full statistics per area, updated in place.
        ids: Pack cell ids.
        pop: People per cell.
        los: ``{preset: score per cell}``, 0-100.
        columns: ``{preset: column name}``.

    Returns:
        ``(sampled rows per area, sampling report per area)``.
    """
    from transitlos.map.build.fields import absolute_fields
    from transitlos.map.build.native_resolution import column_labels
    from transitlos.web import stats_sample

    rows = res / "census_metadata.json"
    labels = column_labels(json.loads(rows.read_text(encoding="utf-8"))) if rows.is_file() else None
    areas = [a for a, v in data.items() if isinstance(v, dict) and isinstance(v.get("h3_cell"), list)]
    info = {}
    new = {}
    for area in areas:
        a = data[area]
        for col, v in aggregate(a["h3_cell"], ids, pop, los, columns).items():
            a[col] = [float(f"{t:.5g}") for t in v]
        refit(a, labels)
        counts = absolute_fields([k for k, v in a.items() if isinstance(v, list)])
        rows, rep = stats_sample.sample_area(a, counts)
        new[area] = _clean(rows)
        (res / f"stats_members_{area}.json").unlink(missing_ok=True)   # file of earlier builds
        info[area] = rep
    return new, info


def _write_area_scripts(res: Path, new: dict) -> None:
    """Write ``stats_data.js`` (first area and the files of the others) and ``stats_<area>.js``."""
    files = {}
    first = "metro" if "metro" in new else next(iter(new))
    for area in new:
        if area == first:
            continue
        body = "window.__statsData = window.__statsData || {};\nwindow.__statsData[" + json.dumps(area) + "] = " + _dump(new[area]) + ";\n"
        (res / f"stats_{area}.js").write_text(body, encoding="utf-8")
        files[area] = f"results/stats_{area}.js?v=" + hashlib.sha1(body.encode("utf-8")).hexdigest()[:12]
    body = "window.__statsData = " + _dump({first: new[first]}) + ";\nwindow.__statsAreaFiles = " + json.dumps(files) + ";\n"
    (res / "stats_data.js").write_text(body, encoding="utf-8")


def run(city: str, ids: np.ndarray, pop: np.ndarray, los: dict, columns: dict) -> dict:
    """Write the statistics files of one city.

    Args:
        city: City folder name.
        ids: Pack cell ids.
        pop: People per cell.
        los: ``{preset: score per cell}``, 0-100.
        columns: ``{preset: column name}``.

    Returns:
        Sampling report per area; empty without statistics.
    """
    res = HERE / city / "results"
    pub, src = res / "stats_data.json", full_file(city)
    if not src.is_file():
        return {}
    data = json.loads(src.read_text(encoding="utf-8"))   # older files may hold NaN
    new, info = _sample_areas(res, data, ids, pop, los, columns)
    info["markers"] = markers(city, data["metro" if "metro" in new else next(iter(new))])
    presets = json.loads((HERE / city / "presets.json").read_text(encoding="utf-8")) if (HERE / city / "presets.json").is_file() else []
    if presets:   # the rows that score the statistics under any other scoring
        from transitlos.web import sample_pack

        web = HERE / city / "web" / city
        shutil.rmtree(web / "sdb_stats", ignore_errors=True)
        ix = sample_pack.build_stats_pack(web, presets, web / "sdb_stats", {a: new[a]["h3_cell"] for a in sorted(new, key=lambda a: a != "metro")})
        info["store"] = {"rows": sum(ix["all"].values()), "error": max(lv["error"] for lv in ix["levels"])}
    _write_area_scripts(res, new)
    pub.write_text(_dump(new), encoding="utf-8")   # the sample, read by the all-cities page
    os.utime(pub, (src.stat().st_atime, src.stat().st_mtime))   # not newer than its source, so the next run reads the full cells
    compare(city, new)
    if (res / "cols").is_dir():
        shutil.rmtree(res / "cols")   # column files of an earlier build
    import lazy_stats
    lazy_stats.run(city)
    _hash(city, res)
    return info


def compare(city: str, areas: dict) -> None:
    """Write ``results/compare_<area>.json``, read by other cities' pages."""
    import build_compare_packs as packs
    from build_city_web import COUNTRY2
    from transitlos.web import page_data

    f = HERE / city / "web" / city / "stats_scoring.json"   # the correlations under the literature scoring
    lit = json.loads(f.read_text(encoding="utf-8")).get("Literature", {}) if f.is_file() else {}
    keep = page_data.shared_columns(packs.column_names(c) for c in packs.CITIES if (HERE / c / "index.html").is_file())
    page_data.compare_file(HERE / city, areas, keep, COUNTRY2, {a: (v or {}).get("correlation") for a, v in lit.items()})


def marker_table(city: str) -> Path:
    """The map table of the potential borders: H3 level 10, or 9 where the page could not hold that many cells."""
    import pandas as pd

    fine, coarse = (HERE / city / "results" / "map_inputs_checkpoint" / f"h3_res{r}.parquet" for r in (10, 9))
    return fine if fine.is_file() and int((pd.read_parquet(fine, columns=["population"])["population"] > 0).sum()) <= MAX_MARKERS else coarse


def curve_density(city: str, d: pd.DataFrame, field: str) -> pd.DataFrame:
    """The map table with the density ``field`` of the statistics (H3 level 9, which the density curve is made of) and, where it counts workplaces, that of people and workplaces in the cell itself."""
    import pandas as pd
    from geohierarchy.h3_vector import cell_areas, cell_ids, cell_text, parents
    from pop_workplaces_density import table
    from transitlos.access import neighbourhood as nb

    workplaces = field in nb.POP_WORKPLACES_COLUMNS
    t = table(city) if workplaces else pd.read_parquet(HERE / city / "results" / "map_inputs_checkpoint" / "h3_res9.parquet", columns=["h3_cell", field])
    ids = cell_ids(d["h3_cell"])
    d = d.assign(**{field: t.drop_duplicates("h3_cell").set_index("h3_cell")[field].reindex(cell_text(parents(ids, 9))).to_numpy()})
    if workplaces and "pop_workplaces_density" not in d:
        d["pop_workplaces_density"] = (d["population"].fillna(0) + d["workplaces"].fillna(0)) / cell_areas(ids)
    return d


def markers(city: str, area: dict) -> int:
    """Write ``web/<city>/markers.bin.gz``, the inhabited cells for the potential borders.

    Args:
        city: City folder name.
        area: Statistics of the city, whose density curve the borders follow.

    Returns:
        The number of cells.
    """
    import pandas as pd
    from transitlos.map.build.stats_payload import OWN_DENSITY
    from transitlos.web import marker_cells

    field = (area.get("equity_curve") or {}).get("field")
    if not field:
        return 0
    d = curve_density(city, pd.read_parquet(marker_table(city)), field)
    own = next((c for c in OWN_DENSITY.get(field, ()) if c in d), field)
    land = pd.read_parquet(HERE / city / "results" / "landuse_markers.parquet", columns=["h3_cell", "unbuildable_share"])
    d = d[["h3_cell", *marker_cells.CITY_COLUMNS[2:5]]].assign(density=d[field], own_density=d[own]).merge(land, on="h3_cell", how="left")
    return marker_cells.write(HERE / city / "web" / city / "markers.bin.gz", d, marker_cells.CITY_COLUMNS, coarse_levels(city))


def coarse_levels(city: str) -> dict:
    """``{level: areas}`` of the census levels drawn before the hexagons, marked as a whole."""
    import re

    import geopandas as gpd

    page = (HERE / city / "index.html").read_text(encoding="utf-8")
    out = {}
    for level, last in re.findall(r'"id": "census:census_(\w+?)_fill(?:__chunk\d+)?"[^}]*?"maxzoom": (\d+)', page):
        f = HERE / city / "results" / "map_inputs_checkpoint" / f"census_{level}.parquet"
        if int(last) <= COARSE_ZOOM and f.is_file():
            out[level] = gpd.read_parquet(f)[["GEOID", "geometry"]].to_crs(4326)
    return out


def _clean(x: object) -> object:
    """Replace NaN and infinity with None."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def _hash(city: str, res: Path) -> None:
    """Update the content hash of ``stats_data.js`` in the city pages."""
    import re

    h = hashlib.sha1((res / "stats_data.js").read_bytes()).hexdigest()[:12]
    for name in ("index.html", "map.html"):
        html = HERE / city / name
        if html.is_file():
            t = html.read_text(encoding="utf-8")
            t2 = re.sub(r"results/stats_data\.js\?v=[0-9a-f]{12}", "results/stats_data.js?v=" + h, t)
            if t2 != t:
                html.write_text(t2, encoding="utf-8")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import bake_city

    for c in [a for a in sys.argv[1:] if not a.startswith("--")]:
        ids, pop, los = bake_city.scores(c)
        print(c, run(c, ids, pop, los, bake_city.COLUMNS), flush=True)
