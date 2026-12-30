"""Bake the scoring a city page opens with (Fit) into the H3 and census tables its map tiles are built from.

    python scoring/bake_city.py <city> [--write]       # without --write: only report

Then rebuild the map (``run_city.py <city> --map-only``)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
PRESET = Path(__file__).resolve().parent / "presets" / "city_score.json"


# preset name -> column of the map tables (the page opens with the first)
COLUMNS = {"Fit": "level_of_service", "Literature": "level_of_service_literature"}


def scores(city: str) -> tuple:
    """Cell ids, people and ``{preset: score of every cell}`` of a city's built pack."""
    import gzip

    from transitlos.web import cellscore

    web = HERE / city / "web" / city
    meta = json.loads((web / "meta.json").read_text())
    ids = np.fromfile(web / "cell_h3.bin", dtype="<u8") if (web / "cell_h3.bin").is_file() else np.frombuffer(gzip.open(web / "cell_h3.bin.gz").read(), dtype="<u8")
    ncol = len(meta.get("count_columns") or [])
    raw = (web / "cell_counts.bin")
    counts = np.fromfile(raw, dtype=np.float32) if raw.is_file() else np.frombuffer(gzip.open(web / "cell_counts.bin.gz").read(), dtype=np.float32)
    pop = counts.reshape(-1, ncol)[:, 0].astype(np.float64)
    out = {pr["name"]: cellscore.cell_scores(web, pr["params"]).astype(np.float64) for pr in json.loads(PRESET.read_text()) if pr["name"] in COLUMNS}
    return ids, pop, out


def census_scores(ckpt: Path, ids: np.ndarray, pop: np.ndarray, los: dict) -> dict:
    """Write every preset's score into the census tables (people-weighted mean of the cells in each polygon).

    Args:
        ckpt: Folder of the map input tables.
        ids: Cell ids of the pack.
        pop: People per cell.
        los: ``{preset: score per cell}``, 0-100.

    Returns:
        Polygons set per table.
    """
    import geopandas as gpd
    import h3

    lat_lon = np.array([h3.cell_to_latlng(format(int(i), "x")) for i in ids])
    pts = gpd.GeoDataFrame({"k": np.arange(len(ids))}, geometry=gpd.points_from_xy(lat_lon[:, 1], lat_lon[:, 0]), crs=4326)
    done = {}
    for f in sorted(ckpt.glob("census_*.parquet")):
        g = gpd.read_parquet(f)
        j = gpd.sjoin(pts, g[["geometry"]].reset_index(drop=True).to_crs(4326), predicate="within")
        j = j[~j.index.duplicated()]
        poly, k = j["index_right"].to_numpy(), j["k"].to_numpy()
        n = len(g)
        w = pop[k]
        wsum, cnt = np.bincount(poly, w, n), np.bincount(poly, minlength=n)
        for name, col in COLUMNS.items():
            if name not in los:
                continue
            v = los[name][k]
            a = np.bincount(poly, w * v, n) / np.where(wsum > 0, wsum, 1)
            b = np.bincount(poly, v, n) / np.where(cnt > 0, cnt, 1)
            val = np.where(wsum > 0, a, np.where(cnt > 0, b, np.nan))
            g[col] = val.astype("float32") if col not in g or not g[col].notna().any() else np.where(np.isnan(val), g[col], val).astype("float32")
        g.to_parquet(f)
        done[f.stem] = int((cnt > 0).sum())
    return done


def mode_shares(city: str, ckpt: Path, ids: np.ndarray, pop: np.ndarray, cell_res: int) -> int:
    """Put the transit share and walking of the survey areas into every map table.

    Args:
        city: City folder name.
        ckpt: Folder of the map input tables.
        ids: Cell ids of the pack.
        pop: People per cell.
        cell_res: H3 resolution of the cells.

    Returns:
        Number of survey areas, 0 without any.
    """
    import geopandas as gpd
    from geohierarchy.h3_vector import cell_text
    from transitlos.access.items import assign_units
    from transitlos.web import mode_columns as M

    f = HERE / city / "results" / "outcomes.parquet"
    if not f.is_file():
        return 0
    u = gpd.read_parquet(f).to_crs(4326).reset_index(drop=True)
    units = {k: pd.to_numeric(u[k], errors="coerce").to_numpy(float) for k in ("share_tc", "walk_share", "active_share", "motorized_part")}
    ids = np.asarray(ids, np.uint64)
    unit = assign_units(np.asarray(cell_text(ids)).astype(str), u)
    lat_lon = None
    for t in sorted([*ckpt.glob("h3_res*.parquet"), *ckpt.glob("census_*.parquet")]):
        g = gpd.read_parquet(t)
        if t.stem.startswith("h3_") and int(t.stem.split("res")[1]) > cell_res:
            row, k = M.from_parents(g["h3_cell"], ids, cell_res)
            g = M.put_units(g, row, unit[k], pop[k], units)
        elif t.stem.startswith("h3_"):
            g = M.put_units(g, M.rows_of_cells(g["h3_cell"], ids), unit, pop, units)
        else:
            if lat_lon is None:
                from geohierarchy.h3_vector import cell_centres

                lat, lon = cell_centres(ids)
                lat_lon = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs=4326)
            j = gpd.sjoin(lat_lon, g[["geometry"]].reset_index(drop=True).to_crs(4326), predicate="within")
            j = j[~j.index.duplicated()]
            row = np.full(len(ids), -1, np.int64)
            row[j.index.to_numpy()] = j["index_right"].to_numpy()
            g = M.put_units(g, row, unit, pop, units)
        g.to_parquet(t)
    return len(u)


def empty_cells(city: str, table: Path, ids: np.ndarray, pop: np.ndarray, los: dict) -> int:
    """Writes ``results/empty_cells.parquet``: the cells to show (``area_run``) inside the area that the finest table lacks, 0 where no station is within reach.

    Args:
        city: City folder name.
        table: The finest table of the map.
        ids: Cell ids of the pack, of the resolution of the table or finer.
        pop: People per cell.
        los: ``{preset: score per cell}``, 0-100.

    Returns:
        Their number.
    """
    import geopandas as gpd
    from geohierarchy.h3_vector import cell_ids, parents
    from transitlos.access.land_cells import polygon_cells
    from transitlos.web import bake

    res, fine = int(table.stem.split("res")[1]), int((int(ids[0]) >> 52) & 15)
    shown = np.unique(parents(pd.read_parquet(HERE / city / "scoring" / "shown_cells.parquet")["cell"].to_numpy(np.uint64), res))
    area = polygon_cells(gpd.read_file(HERE / city / "aoi.gpkg").to_crs(4326).geometry.to_numpy(), res)
    cells = np.setdiff1d(np.intersect1d(shown, area), cell_ids(pd.read_parquet(table, columns=["h3_cell"])["h3_cell"].astype(str)))
    level = {k: bake.aggregate(ids, v, pop, [res], fine)[res] for k, v in los.items()}
    out = {"cell": cells, **{COLUMNS[k]: pd.Series(v, index=u).reindex(cells).fillna(0.0).to_numpy(np.float32) for k, (u, v) in level.items()}}
    pd.DataFrame(out).to_parquet(HERE / city / "results" / "empty_cells.parquet")
    return len(cells)


def run(city: str, write: bool = False) -> dict:
    """Score one city and, with ``write``, patch its tables; returns a summary."""
    from transitlos.web import bake

    ids, pop, los = scores(city)
    ckpt = HERE / city / "results" / "map_inputs_checkpoint"
    res = sorted(int(p.stem.split("res")[1]) for p in ckpt.glob("h3_res*.parquet"))
    cell_res = int((int(ids[0]) >> 52) & 15)
    info = {"cells": len(ids), "mean_score": {k: float((v * pop).sum() / max(pop.sum(), 1e-9)) for k, v in los.items()}, "resolutions": res}
    if write:
        for name, col in COLUMNS.items():
            if name in los:
                info.setdefault("written", {})[col] = bake.patch_tables({r: str(ckpt / f"h3_res{r}.parquet") for r in res if r <= cell_res}, bake.aggregate(ids, los[name], pop, res, cell_res), column=col)
        info["census"] = census_scores(ckpt, ids, pop, los)
        info["shares"] = mode_shares(city, ckpt, ids, pop, cell_res)
        info["empty"] = empty_cells(city, ckpt / f"h3_res{max(r for r in res if r <= cell_res)}.parquet", ids, pop, los)
        import bake_stats
        info["stats"] = bake_stats.run(city, ids, pop, los, COLUMNS)
        (HERE / city / "scoring" / "baked.json").write_text(json.dumps({"presets": {k: COLUMNS[k] for k in los}, "preset": json.loads(PRESET.read_text())[0]["name"], "mean_score": info["mean_score"]["Fit"], "mean_score_by_preset": info["mean_score"]}))
    return info


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    for c in [a for a in sys.argv[1:] if not a.startswith("--")]:
        print(c, run(c, "--write" in sys.argv), flush=True)
