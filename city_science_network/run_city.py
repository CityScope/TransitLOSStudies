"""Run one city; its results and map go under `<city>/`.

    python run_city.py boston [flags]      # flags: `studytools.cli.parse_run_flags`
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "tools")]


def main() -> None:
    """Run the study of the city, or the partial step the flags ask for."""
    from code.city_config import CITY_CONFIGS, CITY_PARAMS, TILE_WORKERS
    from code.study_cache import apply_env, osm_dir, pycensus_dir, resolve_cache_dir, worldpop_dir

    from studytools.cli import parse_run_flags
    from studytools.params import GLOBAL_PARAMS
    from studytools.pipeline import run_city_study

    if len(sys.argv) < 2 or sys.argv[1] not in CITY_CONFIGS:
        raise SystemExit(f"{__doc__}\ncities: {', '.join(CITY_CONFIGS)}")
    city = sys.argv.pop(1)
    cache = resolve_cache_dir()  # --cache-dir, STUDY_CACHE_DIR or TransitLOSStudies/cache
    apply_env(cache)
    flags, workers = parse_run_flags(), TILE_WORKERS.get(city, 4)
    study = {"city_dir": HERE / city, "config": CITY_CONFIGS[city], "params": CITY_PARAMS.get(city, GLOBAL_PARAMS), "census_root": pycensus_dir(cache)}
    if flags.dispatch(**study, default_tile_workers=workers):
        return
    run_city_study(**study, streets_root=osm_dir(cache), worldpop_root=worldpop_dir(cache), reuse_cached_los=flags.reuse_cached_los,
                   tile_workers=workers if flags.tile_workers is None else flags.tile_workers)


if __name__ == "__main__":
    main()
