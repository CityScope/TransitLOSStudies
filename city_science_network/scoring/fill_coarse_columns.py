"""Fill the coarser H3 tables of a map's input checkpoint with the res-11 columns they lack.

    python scoring/fill_coarse_columns.py <city> [<city> ...]

Population-weighted means for relative columns, sums for counts."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent.parent
SKIP = re.compile(r"^(area_|_|resolution$|geometry$|h3_cell$|level_of_service$|population$|__index)|_resolution$")
WMEAN = re.compile(r"share|rate|median|mean|gini|index|ratio|density|per_|pct", re.I)


def parents(cells: pd.Series, res: int) -> np.ndarray:
    """H3 parent ids at ``res`` of cell id strings."""
    idx = np.array([int(c, 16) for c in cells], dtype=np.uint64)
    idx = (idx & ~np.uint64(0xF << 52)) | np.uint64(res << 52)
    return idx | np.uint64((1 << (3 * (15 - res))) - 1)


def run(city: str) -> None:
    """Fill the tables of one city."""
    d = HERE / city / "results" / "map_inputs_checkpoint"
    fine = d / "h3_res11.parquet"
    if not fine.is_file():
        print(city, "no res 11 checkpoint")
        return
    names = pq.read_schema(fine).names
    for r in (5, 7, 8, 9, 10):
        p = d / f"h3_res{r}.parquet"
        if not p.is_file():
            continue
        have = set(pq.read_schema(p).names)
        miss = [c for c in names if c not in have and not SKIP.search(c)]
        if not miss:
            continue
        t = pq.read_table(fine, columns=["h3_cell", "population"] + miss).to_pandas()
        t = t[[c for c in t.columns if c in ("h3_cell", "population") or pd.api.types.is_numeric_dtype(t[c])]]
        miss = [c for c in t.columns if c not in ("h3_cell", "population")]
        key = parents(t["h3_cell"], r)
        w = t["population"].fillna(0).to_numpy(float)
        out = {}
        for c in miss:
            v = t[c].to_numpy(float)
            ok = np.isfinite(v)
            if WMEAN.search(c):
                g = pd.DataFrame({"k": key[ok], "wv": (v * w)[ok], "w": w[ok], "v": v[ok]}).groupby("k")
                s = g.sum()
                out[c] = (s["wv"] / s["w"].where(s["w"] > 0)).fillna(g["v"].mean())
            else:
                out[c] = pd.DataFrame({"k": key[ok], "v": v[ok]}).groupby("k")["v"].sum()
        add = pd.DataFrame(out)
        add.index = ["%x" % k for k in add.index]
        import geopandas as gpd
        g = gpd.read_parquet(p)
        add = add.reindex(g["h3_cell"].to_numpy())
        add.index = g.index
        g = pd.concat([g, add], axis=1)
        g.to_parquet(p)
        print(f"{city} res {r}: +{len(miss)} columns", flush=True)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        run(c)
