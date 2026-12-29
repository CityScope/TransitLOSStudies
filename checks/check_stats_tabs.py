"""Every stats-panel tab and area button must render without page errors, before and after a scoring that is not baked.

    python3 checks/check_stats_tabs.py <city> [--phone]

Needs the rangeserver over ``city_science_network`` on port 8766. Prints OK or FAIL.
"""
from __future__ import annotations

import sys

from playwright.sync_api import Page, sync_playwright


def sweep(pg: Page, errs: list[str], tag: str) -> list:
    """Clicks every area and tab; returns the tabs that fail or render nothing."""
    tabs = pg.eval_on_selector_all("#statsTabRow .statsTabBtn", "els=>els.map(e=>[e.dataset.tab||'',e.textContent.trim()])")
    areas = pg.eval_on_selector_all("#statsAreaBtnRow .statsAreaBtn", "els=>els.map(e=>e.textContent.trim())")
    bad = []
    for ai in range(max(1, len(areas))):
        if areas:
            pg.locator("#statsAreaBtnRow .statsAreaBtn").nth(ai).click(); pg.wait_for_timeout(800)
        for ti, (key, txt) in enumerate(tabs):
            e0 = len(errs); pg.locator("#statsTabRow .statsTabBtn").nth(ti).click(); pg.wait_for_timeout(1200)
            n = pg.evaluate("(()=>{const p=document.getElementById('statsPanel'); if(!p) return -1; const t=p.innerText.trim().length; const g=p.querySelectorAll('svg,canvas,table,img').length; return t+g*1000})()")
            if len(errs) > e0 or n < 20: bad.append((areas[ai] if areas else '-', txt, n, errs[e0:]))
    print(f"{tag}: {len(tabs)} tabs x {max(1, len(areas))} areas, problems: {bad if bad else 'none'}")
    return bad


def main() -> None:
    """Command line."""
    city = sys.argv[1]
    phone = "--phone" in sys.argv
    url = f"http://127.0.0.1:8766/{city}/index.html"
    with sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page(viewport={"width": 390, "height": 800} if phone else {"width": 1400, "height": 900})
        errs, req, size = [], [], {}
        pg.on("pageerror", lambda e: errs.append(str(e)[:160])); pg.on("request", lambda r: req.append(r.url) if "/sdb/" in r.url else None)
        pg.on("response", lambda r: size.__setitem__(r.url, len(r.body())) if "/sdb/" in r.url else None)
        pg.goto(url, wait_until="domcontentloaded", timeout=600000)
        pg.wait_for_function("window.__uSample && __uSample.ready", timeout=900000); pg.wait_for_timeout(3000)
        pg.click("#statsButton"); pg.wait_for_timeout(1500)
        f = sweep(pg, errs, "default scoring")
        pg.evaluate("(()=>{const a=__scoreApi,pr=JSON.parse(JSON.stringify(a.params())); pr.walk_speed=(pr.walk_speed||1.2)*0.6; a.setParams(pr);})()")
        pg.wait_for_function("__uSample.stats().key.indexOf('walk_speed')>=0", timeout=180000); pg.wait_for_timeout(2500)
        f += sweep(pg, errs, "walk speed x0.6 (not baked, from the sample store)")
        print("page errors:", errs[:5] if errs else "none", "| sample requests:", len(req), f"{sum(size.values())/1024:.0f} KB", "| fetched twice:", len(req) - len(set(req)))
        print("OK" if not f and not errs else "FAIL"); b.close()


if __name__ == "__main__":
    main()
