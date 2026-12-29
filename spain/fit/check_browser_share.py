"""Compares the page's transit share (``national_share.js``) with :mod:`transitlos.country.share_model` on 400 res-8 hexagons (literature scoring).

    python3 fit/check_browser_share.py <address of the served map page>

Needs playwright; prints the mean and 95th percentile of the differences.
"""
from __future__ import annotations

import sys

import numpy as np
import polars as pl

import national_score as N
from country_spec import SPAIN
from geohierarchy.h3_vector import cell_ids, cell_text, parents
from transitlos.country import share_model

ASK = """async names => {
    const file = await (await fetch('presets.json')).json();
    return await window.__nationShare.cells(names, {key: 'check', params: null, profiles: null, presets: file.presets || file, model: 'Literature'});
}"""


def expected() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Names, people and share (literature minus fit) of the res-8 hexagons."""
    parts = []
    for f in sorted((N.HERE / SPAIN.units_folder).glob("*/scoring/fit_cells_national.parquet")):
        lit = pl.scan_parquet(f.with_name("scores_default.parquet")).select(pl.col("h3").cast(pl.String), "los")
        parts.append(pl.scan_parquet(f).join(lit, on="h3", how="left", maintain_order="left"))
    d = pl.concat(parts).collect()
    fit, ids, pop = N.load(), cell_ids(d["h3"]), d["pop"].to_numpy().astype(float)
    y = share_model.share(fit, "literature", ids, d["los"].cast(pl.Float64).fill_null(0).to_numpy() / 100, pop, *share_model.modifiers(fit, N.CELLS, ids)) - d["share_fit"].to_numpy()
    c8, i = np.unique(parents(ids, 8), return_inverse=True)
    people = np.bincount(i, pop)
    return np.array([str(x) for x in cell_text(c8)]), people, np.bincount(i, pop * y) / np.maximum(people, 1e-9)


def main(url: str) -> None:
    """Asks the page for the shares and prints the differences."""
    from playwright.sync_api import sync_playwright

    names, people, want = expected()
    k = np.random.default_rng(0).choice(np.flatnonzero(people > 200), 400, replace=False)
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--use-angle=gl-egl", "--enable-gpu", "--ignore-gpu-blocklist"])
        page = browser.new_page(viewport={"width": 1300, "height": 900})
        page.goto(url, wait_until="domcontentloaded")
        page.wait_for_function("window.__nationShare", timeout=60_000)
        page.wait_for_timeout(5000)
        got = np.array([np.nan if x is None else x for x in page.evaluate(ASK, names[k].tolist())])
        browser.close()
    ok = np.isfinite(got)
    e, w = got[ok] - want[k][ok], people[k][ok]
    print(f"{ok.sum()} of {len(k)} hexagons; mean difference {np.average(e, weights=w):+.5f}, mean size {np.average(abs(e), weights=w):.5f}, 95th percentile {np.quantile(abs(e), 0.95):.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
