"""Page test of the nested sample in a browser: accuracy of the unit values, bytes downloaded, no piece fetched twice, speed (also on a slow connection and a phone).

    python3 checks/check_sampling.py <city> [--slow] [--phone]

Needs the rangeserver over ``city_science_network`` on port 8766 (``tools/rangeserver.py``). Exits 1 if a check fails.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "city_science_network"
sys.path[:0] = [str(ROOT / "tools"), str(ROOT.parent / "transitLOS" / "src"), str(ROOT.parent / "geohierarchy" / "src"), str(ROOT.parent / "pyCensus" / "src")]
from transitlos.web import cellscore as C  # noqa: E402
from fancymaps import sampling as S  # noqa: E402

LIMITS = {"load_kb": 650, "scoring_change_kb": 6000, "repeat_ms": 1500, "unit_error_pts": 1.0}


def unit_errors(pg: Page, web: Path, params: dict) -> dict:
    """Compares the loaded units of the page with all cells.

    Args:
        pg: Loaded page.
        web: Web data folder of the city.
        params: Scoring parameters.

    Returns:
        ``{H3 level: (worst error in points, units without a value)}``.
    """
    sc = C.cell_scores(web, params)
    meta = json.loads((web / "meta.json").read_text())
    nc = int(meta["nc"])
    pop = np.fromfile(web / "cell_counts.bin", np.float32).reshape(nc, -1)[:, 0].astype(float)
    ids = np.fromfile(web / "cell_h3.bin", np.uint64)
    worst = {}
    for r in (3, 4, 5, 6, 7, 8):
        par = S.h3_parent(ids, r)
        un, inv = np.unique(par, return_inverse=True)
        full = np.bincount(inv, pop * sc, len(un)) / np.maximum(np.bincount(inv, pop, len(un)), 1e-9)
        hexes = [format(int(x), "x") for x in un]
        got = pg.evaluate("(h)=>h.map(x=>{const v=__uSample.unit('h3_" + str(r) + "',x); return v?v[0]:null;})", hexes)
        e = [abs(g - f) for g, f, pp in zip(got, full, np.bincount(inv, pop, len(un))) if g is not None and pp > 0]
        miss = sum(1 for g, pp in zip(got, np.bincount(inv, pop, len(un))) if g is None and pp > 0)
        loaded = pg.evaluate("(r)=>{const u=__uSample.stats().units['h3_'+r]; return !!u;}", r)
        pp = np.bincount(inv, pop, len(un))
        ok = [(g, f, w) for g, f, w in zip(got, full, pp) if g is not None and w > 0]
        mean_err = abs(sum(g * w for g, f, w in ok) - sum(f * w for g, f, w in ok)) / max(sum(w for g, f, w in ok), 1e-9)   # the area's mean: what the statistics panel reads
        if loaded and e and max(e) > 2:
            bad = sorted(((abs(g - f), x, g, f, w) for x, g, f, w in zip(hexes, got, full, pp) if g is not None and w > 0), reverse=True)[:3]
            print('DEBUG', r, pg.evaluate('JSON.stringify(__uSample.stats().units)'), [(round(b[0], 1), b[1], round(b[2], 1), round(b[3], 1), round(b[4])) for b in bad])
        worst[r] = ((max(e) if e else float("nan")) if loaded else mean_err, miss)
    return worst


def main(city: str, slow: bool, phone: bool) -> int:
    """Runs the sampling checks on a city page.

    Args:
        city: City folder name.
        slow: Emulate a 1.5 Mbit/s, 300 ms connection.
        phone: Phone-size viewport.

    Returns:
        1 if a check fails, else 0.
    """
    fails = []
    req, size = [], Counter()
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 390, "height": 800} if phone else {"width": 1300, "height": 800})
        if slow:   # a poor connection: 1.5 Mbit/s down, 300 ms latency
            c = pg.context.new_cdp_session(pg)
            c.send("Network.emulateNetworkConditions", {"offline": False, "latency": 300, "downloadThroughput": 190_000, "uploadThroughput": 90_000})
        pg.on("request", lambda r: req.append(r.url))
        pg.on("response", lambda r: size.update({r.url: int(r.headers.get("content-length", 0) or 0)}))
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)[:200]))
        pg.goto(f"http://127.0.0.1:8766/{city}/index.html", wait_until="domcontentloaded", timeout=600000)
        pg.wait_for_function("window.__uSample && __uSample.ready", timeout=900000)
        pg.wait_for_timeout(4000)

        def sdb_bytes(since: int = 0) -> tuple[int, float]:
            """Sample requests since index ``since`` and their KB."""
            urls = [u for u in req[since:] if "/sdb" in u]
            return len(urls), sum(size[u] for u in urls) / 1024

        tot = sum(size.values()) / 1e6
        big = sorted(size.items(), key=lambda kv: -kv[1])[:6]
        print(f"page at load: {len(size)} files, {tot:.1f} MB; largest: " + ", ".join(f"{u.split('/')[-1][:28]} {v / 1e6:.1f} MB" for u, v in big))
        n0, kb0 = sdb_bytes()
        print(f"load: {n0} sample requests, {kb0:.0f} KB")
        if kb0 > LIMITS["load_kb"]:
            fails.append(f"load {kb0:.0f} KB")
        # 1. a scoring that is not baked
        params = pg.evaluate("(()=>{const a=__scoreApi,pr=JSON.parse(JSON.stringify(a.params())); pr.walk_speed=(pr.walk_speed||1.2)*0.6; a.setParams(pr); return pr;})()")
        m0 = len(req)
        pg.wait_for_function("__uSample.stats().key.indexOf('walk_speed')>=0", timeout=180000)
        pg.wait_for_timeout(1500)
        n1, kb1 = sdb_bytes(m0)
        print(f"scoring change: {n1} requests, {kb1:.0f} KB")
        if kb1 > LIMITS["scoring_change_kb"]:
            fails.append(f"scoring change {kb1:.0f} KB")
        worst = unit_errors(pg, HERE / city / "web" / city, params)
        print("worst unit error by H3 level (points), units without a value:", {r: (round(v[0], 2), v[1]) for r, v in worst.items()})
        for r, (e, miss) in worst.items():
            if not e <= LIMITS["unit_error_pts"] + 1e-6:   # the levels the stats panel and the coarse map use
                fails.append(f"h3_{r} error {e:.2f}")
        # 2. zoom in, pan, zoom out, second scoring
        steps = []
        for z, ctr in ((11.2, None), (11.2, "pan"), (13, None), (7, None)):
            m1 = len(req)
            pg.evaluate("(a)=>{const m=window.__map||window.__mainMap; const c=m.getCenter(); m.jumpTo({zoom:a[0], center: a[1]?[c.lng+0.12,c.lat+0.05]:[c.lng,c.lat]});}", [z, bool(ctr)])
            pg.wait_for_timeout(9000 if not slow else 25000)
            n, kb = sdb_bytes(m1)
            steps.append((z, ctr, n, round(kb)))
        print("zoom steps (zoom, pan, requests, KB):", steps)
        pg.evaluate("(()=>{const a=__scoreApi,pr=JSON.parse(JSON.stringify(a.params())); pr.walk_speed=pr.walk_speed*1.3; a.setParams(pr); return 1;})()")
        pg.wait_for_timeout(8000)
        # speed of a repeated scoring on what is loaded
        ms = pg.evaluate("(async()=>{const t=performance.now(); await __uSample.prepare(__scoreApi.params(), __scoreApi.defaults?__scoreApi.defaults():__scoreApi.params(), null, __scoreApi.presets()); return performance.now()-t;})()")
        print(f"prepare on cached rows: {ms:.0f} ms")
        if ms > LIMITS["repeat_ms"] * (4 if slow or phone else 1):
            fails.append(f"prepare {ms:.0f} ms")
        dup = [u.split("?")[0] for u in req if "/sdb" in u and not u.split("?")[0].endswith("index.json")]
        d = [k for k, v in Counter(dup).items() if v > 1]
        print(f"sample requests in all: {len(dup)}, fetched twice: {len(d)}")
        if d:
            fails.append(f"fetched twice: {d[:3]}")
        if errs:
            fails.append(f"page errors {errs[:2]}")
        b.close()
    print("FAIL " + "; ".join(fails) if fails else "OK")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], "--slow" in sys.argv, "--phone" in sys.argv))
