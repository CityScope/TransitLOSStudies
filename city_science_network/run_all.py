"""Run the cities in parallel, as the free memory allows (``transitlos.country.memsched``), check their maps, then build the modal-split table and the combined map.

    python run_all.py [city ...]                       # rebuild map and tiles, isochrones reused
    python run_all.py --full boston hamburg            # delete streets, results and tiles first
    python run_all.py --gtfs-only [city ...]           # fetch or build the feeds, check their analysis dates (gtfs_date_audit.csv), stop
    python run_all.py --dry-run                        # estimates only
    python run_all.py --deploy-cmd "<command> {city}"  # run after each finished city

Needs ``additional_data/`` (hand-made feeds, areas and tables nobody publishes: see the README). Missing feeds, WorldPop rasters and street extracts are fetched first (``code/gtfs_fetch.py``). Memory of a city: its measured peak (``peaks.json``), else
4 GB + 0.0015 GB per km2 + 0.00002 GB per stop. A city that runs out of memory is tried again with more, then in smaller pieces (``STUDY_CHUNK_*``).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "tools")]
from studytools.inputs import require_additional_data  # noqa: E402
from transitlos.country.memsched import Job, estimate_from_history, mem_available_gb, run_jobs  # noqa: E402

CITIES = ["andorra", "beerseba", "boston", "concepcion", "gipuzkoa", "guadalajara", "hamburg", "san_francisco", "shanghai", "taipei", "toronto"]
CHUNK_STEPS = [{"STUDY_CHUNK_H3_RES": str(r), "STUDY_CHUNK_BUFFER_M": str(m)} for r, m in ((4, 2000), (5, 1500), (6, 1000))]


def area_km2(city: str) -> float:
    """Processing area of a city."""
    import geopandas as gpd

    return float(gpd.read_file(HERE / city / "aoi.gpkg").to_crs(6933).geometry.union_all().area / 1e6)


def n_stops(city: str) -> int:
    """Stops in the feeds of a city."""
    n = 0
    for f in (HERE / city / "gtfs").glob("*/stops.txt"):
        with open(f, "rb") as fh:
            n += max(sum(1 for _ in fh) - 1, 0)
    return n


def estimate_gb(city: str) -> float:
    """Memory a city needs."""
    formula = 4.0 + 0.0015 * area_km2(city) + 0.00002 * n_stops(city)
    est = estimate_from_history(city, formula, HERE.parent / "peaks.json")
    return est if est <= formula * 4 else formula


def fetch_inputs(cities: list[str]) -> list[str]:
    """Fetch or build what is missing; the cities that can run."""
    from code.gtfs_fetch import ensure_gtfs, ensure_inputs

    ready = [c for c in cities if ensure_gtfs(c) and ensure_inputs(c)]
    if len(ready) < len(cities):
        print(f"left out, inputs missing: {sorted(set(cities) - set(ready))}", flush=True)
    return ready


def clear(city: str) -> None:
    """Delete everything computed for a city."""
    for sub in ("streets", "results", "map_tiles"):
        shutil.rmtree(HERE / city / sub, ignore_errors=True)
    (HERE / city / "logs").mkdir(exist_ok=True)


def deploy_step(command: str, city: str) -> Callable[[], None]:
    """The step after a finished city: ``command`` with its name."""
    def run() -> None:
        r = subprocess.run(command.format(city=city), shell=True, cwd=HERE)
        print(f"[{'live' if r.returncode == 0 else 'DEPLOY FAIL'}] {city}", flush=True)
    return run


def map_ok(city: str, logs: Path) -> bool:
    """The checks of a finished map: its data files, and the page in a browser (``<logs>/check_<city>.log``)."""
    with open(logs / f"check_{city}.log", "w") as log:
        return all(subprocess.run([sys.executable, *map(str, cmd)], cwd=HERE, stdout=log, stderr=log).returncode == 0
                   for cmd in (("-m", "transitlos.checks.map_data", "city", HERE / city), ("-m", "fancymaps.testing", HERE, f"{city}/map.html", logs / f"{city}.png", "--wait", 30)))


def parse_args() -> argparse.Namespace:
    """The command line."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cities", nargs="*", help="default: all")
    ap.add_argument("--full", action="store_true", help="delete streets, results and tiles, recompute the isochrones")
    ap.add_argument("--gtfs-only", action="store_true", help="only fetch the feeds and check their dates")
    ap.add_argument("--deploy-cmd", default=None, help="shell command after each finished city; {city} is replaced")
    ap.add_argument("--reserve-gb", type=float, default=40.0)
    ap.add_argument("--max-parallel", type=int, default=2)
    ap.add_argument("--log-dir", default=str(HERE / "logs_run_all"))
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def main() -> int:
    """Run the cities; 1 when one failed."""
    a = parse_args()
    cities = a.cities or CITIES
    require_additional_data(HERE)
    if a.gtfs_only:
        from code.gtfs_audit import city_inputs
        from transitlos.transit.day_audit import audit_many

        fetch_inputs(cities)
        audit_many(cities, city_inputs, HERE / "gtfs_date_audit.csv")
        return 0
    ready = cities if a.dry_run else fetch_inputs(cities)
    est = {c: estimate_gb(c) for c in ready}
    print(f"available now: {mem_available_gb():.0f} GB; estimates (GB): " + ", ".join(f"{c} {est[c]:.0f}" for c in sorted(ready, key=lambda c: -est[c])), flush=True)
    if a.dry_run:
        return 0
    jobs = []
    for c in ready:
        if a.full:
            clear(c)
        cmd = [sys.executable, "-u", "run_city.py", c, "--rebuild-tiles", "--use-pmtiles"] + (["--no-reuse-cached-los"] if a.full else [])
        jobs.append(Job(c, cmd, est[c], after=deploy_step(a.deploy_cmd, c) if a.deploy_cmd else None, dial=[dict(s) for s in CHUNK_STEPS]))
    failed = run_jobs(jobs, cwd=HERE, log_dir=a.log_dir, reserve_gb=a.reserve_gb, max_parallel=a.max_parallel, peaks=HERE.parent / "peaks.json") + sorted(set(cities) - set(ready))
    failed += [c for c in ready if c not in failed and not map_ok(c, Path(a.log_dir))]
    for step in ("code.modal_split", "code.combined_map"):
        subprocess.run([sys.executable, "-m", step], cwd=HERE, check=False)
    print(f"finished; failed: {failed or 'none'}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
