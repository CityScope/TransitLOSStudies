"""Street-network centrality of a city's H3 cells: ``<city>/scoring/street_centrality.parquet``.

    python scoring/street_centrality.py [city ...]

Best street node inside the cell (nearest within 100 m if none), at the run's resolution. Betweenness, harmonic closeness, length and nodes
at 1 and 3 km (betweenness also 10 km, sampled), from ``UrbanAccessAnalyzer.StreetNetwork.centrality_h3``."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import polars as pl
from UrbanAccessAnalyzer import StreetNetwork

HERE = Path(__file__).resolve().parents[1]
CITIES = ["andorra", "beerseba", "boston", "concepcion", "gipuzkoa", "guadalajara", "hamburg", "san_francisco", "shanghai", "taipei", "toronto"]
RADII = (1000, 3000)
WIDE_M, WIDE_SAMPLE = 10000.0, 10000   # metro-scale betweenness from this many sampled sources
NAMES = {f"{m}_{r}m": f"{n}{r // 1000}km" for r in RADII for m, n in (("betweenness", "streetBetweenness"), ("harmonic", "streetHarmonicCloseness"), ("length", "streetLength"), ("nodes", "nNodes"))}


def run(city: str) -> Path:
    """Write the table of one city and return its path."""
    import h3
    from UrbanAccessAnalyzer.csr_network import CsrNetwork

    t0 = time.time()
    net = StreetNetwork.load(str(HERE / city / "streets"))
    res = json.load(open(HERE / city / "scoring" / "run.json"))["resolution"]
    cells = pl.read_parquet(HERE / city / "scoring" / "cell_stops.parquet", columns=["h3"])["h3"].to_list()
    street_cells = CsrNetwork(net.nodes, net.edges, net.crs).edge_cell_records(res)[0]
    cells = sorted(set(cells) | {h3.int_to_str(int(c)) for c in street_cells})
    out = net.centrality_h3(resolution=res, radii=tuple(float(r) for r in RADII), measures=("betweenness", "harmonic", "length", "nodes"), cells=cells).rename({"h3_cell": "h3", **NAMES})
    wide = net.centrality_h3(resolution=res, radii=(WIDE_M,), measures=("betweenness",), cells=cells, sample=WIDE_SAMPLE).rename({"h3_cell": "h3", f"betweenness_{WIDE_M:g}m": "streetBetweenness10km"})
    out = out.join(wide, on="h3")
    area = {r: math.pi * (r / 1000.0) ** 2 for r in RADII}   # km2 of the circle
    out = out.with_columns(
        [(pl.col(f"streetLength{r // 1000}km") / 1000.0 / area[r]).alias(f"streetLength_per_km2_radius_{r // 1000}km") for r in RADII]
        + [(pl.col(f"nNodes{r // 1000}km") / area[r]).alias(f"nNodes_per_km2_radius_{r // 1000}km") for r in RADII])
    path = HERE / city / "scoring" / "street_centrality.parquet"
    out.write_parquet(path)
    print(f"{city}: {out.height} cells ( {len(cells)}), {len(net.nodes)} nodes, {time.time() - t0:.0f} s, empty cells {int(out['streetBetweenness1km'].is_nan().sum())}", flush=True)
    return path


if __name__ == "__main__":
    for c in (sys.argv[1:] or CITIES):
        run(c)
