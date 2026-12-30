"""Per-unit pipeline of a nation-wide study (``transitlos.country``), memory-scheduled; a study calls :func:`main` with its ``CountrySpec``.

Phases: pipeline (per unit), national (once: stations and profiles), part (per unit), merge (per unit, with neighbours), smallest first.
Done units and units in ``no_transit.txt`` are skipped. Writes into the unit folders.
"""
from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional, Sequence

import geopandas as gpd

from . import cache as sc

PIPELINE_DONE = ("results", "metro", "downloads", "h3_res11.parquet")


def prepare(spec: object, code: str, route_attributes: Optional[Callable] = None) -> Path:
    """The folder of a unit with its area, margin, feeds and the name of its street extract. The margin is cut at the border: nothing outside the country is processed.

    Args:
        spec: The country (``transitlos.country.spec.CountrySpec``).
        code: The unit.
        route_attributes: ``f(folder)`` that writes ``route_attributes.parquet`` (route and authority level of the unit's routes), whose values the pipeline adds to every stop group.

    Returns:
        The unit folder.

    Raises:
        SystemExit: Unknown unit.
    """
    from transitlos.transit.buffered_area import prepare_area

    folder, units = spec.unit(code), spec.polygons()
    if code not in units.index:
        raise SystemExit(f"unknown unit {code}")
    unit = units.loc[[code]].reset_index()
    area = prepare_area(folder, unit, spec.long_reach_m, spec.metric_crs, [spec.feeds], clip=units.union_all().buffer(0.0005))
    if not (folder / "pbf.txt").exists():
        from pygeofeatures.osm import download_geofabrik

        (folder / "pbf.txt").write_text(Path(download_geofabrik(gpd.GeoDataFrame(geometry=[area], crs=4326), output_folder=str(sc.osm_dir(sc.resolve_cache_dir())))).name)
    if not (folder / "core.gpkg").exists():
        unit[["geometry"]].to_file(folder / "core.gpkg", driver="GPKG")   # refined to the main municipality once the census units are loaded
    if route_attributes:
        route_attributes(folder)
    return folder


def pipeline(spec: object, code: str, iso3: str, worldpop: str, route_attributes: Optional[Callable] = None, without_transit: Sequence[str] = ()) -> None:
    """The city pipeline for one unit (results only, no map).

    Args:
        spec, code, route_attributes: As :func:`prepare`.
        iso3: ISO3 code of the country.
        worldpop: File name of its WorldPop raster.
        without_transit: Units with people but no transit stop: their cells stay, with level of service 0.
    """
    from .config import CityConfig
    from .params import GLOBAL_PARAMS
    from .pipeline import run_city_study

    os.environ.setdefault("UAA_CHUNK_WORKERS", "4")
    folder = prepare(spec, code, route_attributes)
    if code in without_transit:
        os.environ["STUDY_ALLOW_NO_TRANSIT"] = "1"
        (folder / "no_transit.txt").unlink(missing_ok=True)
    cfg = CityConfig(key=f"{spec.country}_{code}", display_name=str(spec.polygons().loc[code, "name"]), geocode_name=spec.country.title(), country=iso3, census_states=None, pbf_filename=(folder / "pbf.txt").read_text(),
                     worldpop_filename=worldpop, stops_per_feed=True, worldpop_layers=False, street_crop_connected=False)
    params = dataclasses.replace(GLOBAL_PARAMS, h3_resolution=11, isochrone_chunk_h3_resolution=5, isochrone_chunk_buffer_m=2000.0)   # cells of res 11 (about 25 m)
    cache = sc.resolve_cache_dir()
    sc.apply_env(cache, spec.country)
    try:
        run_city_study(city_dir=folder, config=cfg, params=params, streets_root=sc.osm_dir(cache), worldpop_root=sc.worldpop_dir(cache), census_root=sc.pycensus_dir(cache, spec.country), tile_workers=1, build_map=False)
    except ValueError as e:
        if "no feed produced any scored stop" not in str(e):
            raise
        (folder / "no_transit.txt").write_text(str(e))
        print("no transit in unit", code, flush=True)


def merge(spec: object, code: str) -> None:
    """The final cells of a unit; its streets and feeds are then no longer needed and removed."""
    from transitlos.country import run

    from transitlos.country.compact import compact

    folder = spec.unit(code)
    run.merge(spec, folder, sorted(p for p in folder.parent.iterdir() if p.is_dir()))
    print(f"compacted unit {code}: {compact(folder) / 1e6:.0f} MB freed", flush=True)


def run_all(spec: object, script: Path, codes: Sequence[str], parallel: int = 3) -> None:
    """Run the phases over the units, each step a memory-capped process of ``script <step> <unit>``.

    Args:
        spec: The country.
        script: The study script.
        codes: Unit ids.
        parallel: Maximum processes at once.

    Raises:
        SystemExit: A phase failed.
    """
    from transitlos.country.memsched import Job, run_jobs

    os.environ.setdefault("PYTHONUTF8", "1")   # background scopes may have no UTF-8 locale
    cmd, here = lambda *a: [sys.executable, "-u", str(script), *a], Path(script).resolve().parent
    skip = lambda c: (spec.unit(c) / "no_transit.txt").exists()   # noqa: E731

    def phase(name: str, memory_gb: float, done: tuple) -> None:
        """Run one step for the units without the file ``done``."""
        jobs = [Job(f"{name}_{c}", cmd(name, c), memory_gb) for c in codes if not skip(c) and not spec.unit(c).joinpath(*done).exists()]
        print(f"phase {name}: {len(jobs)} units", flush=True)
        failed = run_jobs(jobs, cwd=here, log_dir=here / f"logs_{name}", max_parallel=parallel, peaks=Path(__file__).resolve().parents[2] / "peaks.json") if jobs else []
        if failed:
            raise SystemExit(f"phase {name} failed for {failed}: re-run after fixing (finished units are skipped)")

    phase("pipeline", 16.0, PIPELINE_DONE)
    if not (spec.scoring / "stations.parquet").exists():
        subprocess.run(cmd("national"), cwd=here, check=True)
    phase("part", 8.0, ("scoring", "part.parquet"))
    phase("merge", 6.0, ("scoring", "scores_default.parquet"))


def by_size(spec: object) -> list:
    """Ids of the units, the smallest area first."""
    return spec.polygons().to_crs(spec.metric_crs).area.sort_values().index.tolist()


def main(spec: object, script: str, args: Sequence[str], **options: object) -> None:
    """The command line of a study: ``all`` | ``<unit> ...`` | ``pipeline|part|merge <unit> ...`` | ``national``.

    Args:
        spec: The country.
        script: File of the calling script.
        args: Its arguments.
        options: Of :func:`pipeline`.
    """
    from transitlos.country import run

    step, rest = (args[0], list(args[1:])) if args else ("", [])
    if step == "national":
        run.national(spec)
    elif step == "pipeline":
        for c in rest:
            pipeline(spec, c, **options)
    elif step == "part":
        for c in rest:
            run.part(spec, spec.unit(c), sc.osm_dir(sc.resolve_cache_dir()))
    elif step == "merge":
        for c in rest:
            merge(spec, c)
    elif step:
        run_all(spec, Path(script), by_size(spec) if step == "all" else list(args), int(os.environ.get("STUDY_PARALLEL", "3")))
    else:
        raise SystemExit("usage: all | <unit> ... | pipeline|part|merge <unit> ... | national")
