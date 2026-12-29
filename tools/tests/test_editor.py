"""The map editor (edit.js engine and score_edit.js interface) on a built city page, in headless Chromium.

Needs `city_science_network/boston/index.html` with its data, playwright and chromium; skipped otherwise.
"""
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pw = pytest.importorskip("playwright.sync_api")
PAGE = Path(__file__).resolve().parents[2] / "city_science_network" / "boston"
pytestmark = pytest.mark.skipif(not (PAGE / "index.html").is_file(), reason="the Boston  page is not built here")

ENGINE_JS = """
(async () => {
  const api = window.__scoreApi, D = api.area(), E = D.edit; await E.load();
  const S0 = D.S, P = D.P, out = [];
  const snap = () => ({md: D.md.slice(), hh: D.hh.slice(), vv: D.vv.slice(), np: D.np.slice()});
  const diffs = (a, b) => { let bad = 0; for (let i = 0; i < S0 * P; i++) if (a.md[i] !== b.md[i] || Math.abs(a.hh[i] - b.hh[i]) > 1e-4 * (1 + Math.abs(b.hh[i])) || Math.abs(a.vv[i] - b.vv[i]) > 1e-4 * (1 + Math.abs(b.vv[i]))) bad++;
                           for (let s = 0; s < S0; s++) if (a.np[s] !== b.np[s]) bad++; return bad; };
  const bestH = (s) => { let b = Infinity; for (let j = 0; j < D.np[s]; j++) b = Math.min(b, D.hh[s * P + j]); return b; };
  const bestV = (s) => { let b = 0; for (let j = 0; j < D.np[s]; j++) b = Math.max(b, D.vv[s * P + j]); return b; };
  const mainV = (s) => { let h = Infinity, v = 0; for (let j = 0; j < D.np[s]; j++) if (D.hh[s * P + j] < h) { h = D.hh[s * P + j]; v = D.vv[s * P + j]; } return v; };   // speed of the most frequent service (rare runs may be faster)
  const ok = (name, pass, info) => out.push({name, pass, info});
  const base = snap();
  let ch = await E.apply(); ok('no edits change nothing', ch.stations.length === 0 && diffs(snap(), base) === 0, ch.stations.length);
  let r = -1, own = [];   // a frequent route with stations of its own
  for (let i = 0; i < E.routes.length; i++) { const st = E.routes[i].st; if (st.length < 8 || st.length > 60) continue;
    const mine = st.filter((s) => (E.stRoutes.get(s) || []).length === 1 && D.np[s] > 0 && bestH(s) < 40); if (mine.length >= 4) { r = i; own = mine.slice(0, 30); break; } }
  ok('a route with its own stations exists', r >= 0, r);
  const h0 = own.map(bestH), v0 = own.map(mainV), med = (x) => x.slice().sort((a, b) => a - b)[Math.floor(x.length / 2)];
  E.edit(r).del = true; await E.apply(); ok('delete a route: its own stations lose their service', own.every((s) => D.np[s] === 0), own.length);
  E.edit(r).del = false; await E.apply(); ok('restoring the route restores the profiles', diffs(snap(), base) === 0);
  E.edit(r).h = 2; await E.apply(); const rh = med(own.map((s, i) => bestH(s) / h0[i])); ok('headway x2 gives about twice the headway', rh > 1.8 && rh < 2.3, rh);
  E.edit(r).h = 1; await E.apply(); ok('headway back restores', diffs(snap(), base) === 0);
  E.edit(r).v = 2; await E.apply(); const rv = med(own.map((s, i) => mainV(s) / v0[i])); ok('speed x2 gives about twice the speed', rv > 1.8 && rv < 2.2, rv);
  E.edit(r).v = 1; await E.apply();
  E.edit(r).mode = 2; await E.apply(); ok('mode rail gives rail profiles', own.every((s) => { let m = -1; for (let j = 0; j < D.np[s]; j++) m = Math.max(m, D.md[s * P + j]); return m === 2; }));
  E.edit(r).mode = null; await E.apply(); ok('mode back restores', diffs(snap(), base) === 0);
  const s1 = own[0]; E.stDel.add(s1); await E.apply(); ok('delete a stop removes its service', D.np[s1] === 0); E.stDel.delete(s1); await E.apply(); ok('restoring the stop restores', diffs(snap(), base) === 0);
  let lon0 = 0, lat0 = 0, n = 0; for (let c = 0; c < D.nc; c += 97) { lon0 += D.cx[c]; lat0 += D.cy[c]; n++; } lon0 /= n; lat0 /= n;
  const free = (lon, lat) => { for (let k = 0; k < 400; k++) { const x = lon + 0.0007 * k, y = lat + 0.0005 * k; let near = false;
    for (let s = 0; s < S0; s++) { if (Math.hypot((x - E.lonlat[2 * s]) * 111320 * Math.cos(y * Math.PI / 180), (y - E.lonlat[2 * s + 1]) * 110574) < 200) { near = true; break; } } if (!near) return [x, y]; } return [lon, lat]; };
  const [xa, ya] = free(lon0, lat0), [xb, yb] = free(xa + 0.006, ya + 0.004), losBefore = D.los.slice();
  const a = E.addStation(xa, ya, 'T1'), b = E.addStation(xb, yb, 'T2'); ok('new stations are new and distinct', a >= S0 && b >= S0 && a !== b);
  const rn = E.addRoute({name: 'Test', mode: 2, h: 5, v: 40, color: '#ff0000', st: [a, b], coords: [[xa, ya], [xb, yb]]}); ch = await E.apply(); api.recomputeEdit(ch, true);
  ok('new line gets its headway and speed', D.np[a] > 0 && Math.abs(bestH(a) - 5) < 1.5 && bestV(a) > 25, [bestH(a), bestV(a)]);
  let up = 0, down = 0; for (let c = 0; c < D.nc; c++) { if (D.los[c] > losBefore[c] + 1e-6) up++; else if (D.los[c] < losBefore[c] - 1e-6) down++; }
  ok('new line raises scores and never lowers them', up > 0 && down === 0, [up, down]);
  E.removeNewRoute(rn); ch = await E.apply(); api.recomputeEdit(ch, true); let back = 0; for (let c = 0; c < D.nc; c++) if (Math.abs(D.los[c] - losBefore[c]) > 1e-4) back++;
  ok('removing the new line gives back the scores', D.np[a] === 0 && D.np[b] === 0 && back === 0, back);
  E.edit(r).h = 1.5; E.edit(r).v = 0.8; await E.apply(); const edited = snap(), ser = E.serialize(); await E.reset(); ok('reset restores the exported profiles', diffs(snap(), base) === 0);
  E.restore(ser); await E.apply(); ok('serialize + restore reproduces the edits', diffs(snap(), edited) === 0); await E.reset();
  return out;
})()
"""


@pytest.fixture(scope="module")
def page():
    """The served page with the editor open."""
    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *a, **k):
            """Silences the request log."""
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(PAGE)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    with pw.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"chromium is not available: {e}")
        pg = browser.new_page(viewport={"width": 1400, "height": 900})
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/index.html", wait_until="load", timeout=120000)
        pg.wait_for_function("window.__scoreApi && window.__scoreApi.loaded !== undefined", timeout=120000)
        pg.wait_for_timeout(6000)
        pg.evaluate("document.getElementById('routeEditToggleBtn').click()")   # the button is hidden: the Scenarios tab opens the editor through it
        pg.wait_for_timeout(5000)
        pg.errors = errors
        yield pg
        browser.close()
    srv.shutdown()


def test_engine(page):
    """All engine checks pass."""
    checks = page.evaluate(ENGINE_JS)
    failed = [c for c in checks if not c["pass"]]
    assert not failed, failed
    assert not page.errors


def open_line(page, info):
    """The line's card in the editor's panel: a click on the map, then the line itself where several run together."""
    if page.locator("#feDetail [data-close]").count():
        page.locator("#feDetail [data-close]").first.click()
        page.wait_for_timeout(500)
    page.mouse.move(info["x"], info["y"])
    page.wait_for_timeout(600)
    page.mouse.click(info["x"], info["y"])
    page.wait_for_selector("#feDetail input[type=number], #feDetail [data-r]", timeout=20000)
    pick = page.locator(f"#feDetail [data-r='{info['r']}']")
    if not page.locator("#feDetail input[type=number]").count() and pick.count():
        pick.first.click()
        page.wait_for_selector("#feDetail input[type=number]", timeout=20000)


def test_interface(page):
    """Edit, delete, draw and undo by clicking."""
    info = page.evaluate("""async () => {
      const D = window.__scoreApi.area(), E = D.edit; await E.load(); const m = window.__mainMap || window.__map;
      for (const f of E.lines.features) { const rid = f.properties.r !== undefined ? f.properties.r : f.properties.route, c = f.geometry.coordinates, g = f.geometry.type === 'MultiLineString' ? c[0] : c;
        if (g && g.length > 20 && E.routes[rid] && E.routes[rid].st.length > 15) { const pt = g[Math.floor(g.length / 2)]; m.jumpTo({center: pt, zoom: 15}); await new Promise((r) => setTimeout(r, 2500));
          const px = m.project(pt), rect = m.getCanvas().getBoundingClientRect(); return {r: rid, x: rect.left + px.x, y: rect.top + px.y}; } }
    }""")
    r = info["r"]
    state = lambda: page.evaluate(f"(()=>{{const E=window.__scoreApi.area().edit; const e=E.route[{r}]||{{}}; return {{h:e.h,v:e.v,del:!!e.del,edits:E.hasEdits(),newRoutes:E.newRoutes.filter(x=>!x.gone).length}}}})()")  # noqa: E731
    open_line(page, info)
    fields = page.locator("#feDetail input[type=number]")
    assert fields.count() == 2
    h0 = float(fields.nth(0).input_value())
    fields.nth(0).fill(str(round(2 * h0, 1)))
    fields.nth(0).press("Enter")
    page.wait_for_timeout(2500)
    assert abs(state()["h"] - 2) < 0.1
    page.keyboard.press("Control+z")
    page.wait_for_timeout(1500)
    assert not state()["edits"]
    open_line(page, info)
    page.locator("#feDetail").get_by_text("Delete line", exact=True).first.click()
    page.wait_for_timeout(2500)
    assert state()["del"]
    page.keyboard.press("Control+z")
    page.wait_for_timeout(1500)
    assert not state()["edits"]
    page.get_by_role("button", name="New line").click()
    for dx, dy in ((-250, 200), (-150, 260), (-40, 300)):
        page.mouse.click(info["x"] + dx, info["y"] + dy)
        page.wait_for_timeout(500)
    page.keyboard.press("Enter")
    page.wait_for_timeout(2500)
    assert state()["newRoutes"] == 1
    page.keyboard.press("Control+z")        # also while the new line's name field has the focus
    page.wait_for_timeout(1500)
    assert state()["newRoutes"] == 0 and not state()["edits"]
    assert not page.errors
