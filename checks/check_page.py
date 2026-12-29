"""Tests a built map before deploying it: serves its folder, opens the page in Chromium, fails on page or console errors, failed requests or a blank map.

    python3 check_page.py SERVE_ROOT PAGE_PATH OUT_PNG [--wait 25]
    e.g. check_page.py .../city_science_network andorra/map.html /tmp/andorra.png

Saves a screenshot, prints MAP_TEST_OK or MAP_TEST_FAIL with the reasons; exit code 0 / 1.
"""
from __future__ import annotations

import functools
import http.server
import socket
import sys
import threading
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rangeserver import H  # noqa: E402

OPTIONAL = ("world_quantiles.json", "favicon.ico", "combined_map", ".build", "/fonts/")   # optional site-root files and basemap glyphs

CANVAS_COLOURS_JS = """() => { const c = document.querySelector('canvas'); if (!c) return -1;
        try { const g = document.createElement('canvas'); g.width = 64; g.height = 64; const x = g.getContext('2d'); x.drawImage(c, 0, 0, 64, 64);
              const d = x.getImageData(0, 0, 64, 64).data; let v = new Set(); for (let i = 0; i < d.length; i += 4) v.add(d[i] + ',' + d[i+1] + ',' + d[i+2]);
              return v.size; } catch (e) { return -2; } }"""


def serve(root: str) -> tuple[http.server.ThreadingHTTPServer, int]:
    """Serves ``root`` with Range support on a free local port in a thread; returns server and port."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(H, directory=root))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, port


def open_page(url: str, out_png: str, wait: float) -> tuple[int, list[str], list[str], list[str]]:
    """Loads the page and saves a screenshot.

    Args:
        url: Page address.
        out_png: Screenshot file.
        wait: Seconds to wait after the load.

    Returns:
        Canvas colours (-1 no canvas, -2 unreadable), page errors, console errors and failed requests.
    """
    errors, failed, console = [], [], []
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-gl=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"])
        pg = b.new_page(viewport={"width": 1500, "height": 950})
        pg.on("pageerror", lambda e: errors.append(str(e)[:300]))
        pg.on("console", lambda m: console.append(m.text[:300]) if m.type == "error" else None)
        pg.on("response", lambda r: failed.append(f"{r.status} {r.url}") if r.status >= 400 and not any(o in r.url for o in OPTIONAL) else None)
        # an aborted request is the page's self-reload (adds ?v=<build id>), not a failure
        pg.on("requestfailed", lambda r: failed.append(f"failed {r.url}") if not any(o in r.url for o in OPTIONAL) and not r.url.split("?")[0].endswith(".html")
              and "ERR_ABORTED" not in (r.failure or "") else None)
        pg.goto(url, wait_until="load", timeout=180000)
        time.sleep(wait)
        drawn = pg.evaluate(CANVAS_COLOURS_JS)
        pg.screenshot(path=out_png)
        b.close()
    return drawn, errors, console, failed


def vivid_pixels(png: str) -> int:
    """Coloured pixels of the shrunk screenshot (the basemap is grey)."""
    im = Image.open(png).convert("RGB").resize((300, 190))
    px = list(im.getdata())
    return sum(1 for r, g, b2 in px if max(r, g, b2) - min(r, g, b2) > 60)


def main() -> int:
    """Runs the test and prints the result."""
    root, page_path, out_png = sys.argv[1], sys.argv[2], sys.argv[3]
    wait = float(sys.argv[sys.argv.index("--wait") + 1]) if "--wait" in sys.argv else 25.0
    srv, port = serve(root)
    drawn, errors, console, failed = open_page(f"http://127.0.0.1:{port}/{page_path}", out_png, wait)
    srv.shutdown()
    console = [c for c in console if not any(o in c for o in OPTIONAL) and "Failed to load resource" not in c]
    bad = errors + console + failed
    vivid = vivid_pixels(out_png)
    if drawn == -1:
        bad.append("no map canvas")
    if vivid < 40:
        bad.append(f"map looks empty ({vivid} coloured pixels in the screenshot)")
    print(f"coloured pixels {vivid}")
    print(f"canvas colours {drawn}; page errors {len(errors)}; console errors {len(console)}; failed requests {len(failed)}")
    for x in bad[:15]:
        print("  ", x)
    print("MAP_TEST_OK" if not bad else "MAP_TEST_FAIL")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
