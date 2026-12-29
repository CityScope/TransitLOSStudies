"""Put the correlations and density curves of ``build_report.py`` into the statistics files a city page opens with.

    python scoring/adopt_report.py <city> [<city> ...]     # rewrites <city>/results/stats_*.js and stats_data.json

Every area takes the result of the first preset (Fit) from ``web/<city>/stats_scoring.json``."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parents[1]
KEYS = ("correlation", "equity_curve")


def _swap(line: str, head: str, change: Callable[[dict], dict]) -> str:
    """Pass the JSON of ``<head><JSON>;`` through ``change``.

    Args:
        line: The script line.
        head: Text before the JSON.
        change: Function on the decoded JSON.

    Returns:
        The new line.
    """
    assert line.startswith(head) and line.endswith(";"), line[:80]
    return head + json.dumps(change(json.loads(line[len(head):-1])), separators=(",", ":"), allow_nan=False) + ";"


def run(city: str) -> dict:
    """Write the first preset's results; returns ``{area: density column of its curve}``."""
    import bake_stats

    res = HERE / city / "results"
    f = HERE / city / "web" / city / "stats_scoring.json"
    if not f.is_file() or not (res / "stats_data.js").is_file():
        return {}
    rep = next(iter(json.loads(f.read_text(encoding="utf-8")).values()))
    pick = lambda area, a: {**a, **{k: rep[area][k] for k in KEYS if (rep.get(area) or {}).get(k)}}  # noqa: E731
    done, files = {}, {}
    for area in rep:
        js = res / f"stats_{area}.js"
        if not js.is_file():
            continue
        lines = js.read_text(encoding="utf-8").split("\n")
        lines[1] = _swap(lines[1], f"window.__statsData[{json.dumps(area)}] = ", lambda a: pick(area, a))
        body = "\n".join(lines)
        js.write_text(body, encoding="utf-8")
        files[area] = f"results/{js.name}?v=" + hashlib.sha1(body.encode("utf-8")).hexdigest()[:12]
        done[area] = (rep[area].get("equity_curve") or {}).get("field")
    lines = (res / "stats_data.js").read_text(encoding="utf-8").split("\n")
    lines[0] = _swap(lines[0], "window.__statsData = ", lambda d: {a: pick(a, v) for a, v in d.items()})
    lines[1] = _swap(lines[1], "window.__statsAreaFiles = ", lambda d: {**d, **files})
    (res / "stats_data.js").write_text("\n".join(lines), encoding="utf-8")
    pub = res / "stats_data.json"
    if pub.is_file():
        st, data = pub.stat(), json.loads(pub.read_text(encoding="utf-8"))
        pub.write_text(bake_stats._dump(bake_stats._clean({a: (pick(a, v) if isinstance(v, dict) else v) for a, v in data.items()})), encoding="utf-8")
        os.utime(pub, (st.st_atime, st.st_mtime))   # bake_stats.py tells a new map build by this date
    bake_stats._hash(city, res)
    return done


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    for c in sys.argv[1:]:
        print(c, run(c), flush=True)
