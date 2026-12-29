"""One cache folder for every study, ``TransitLOSStudies/cache``, set by the study with :func:`apply_env`.

Sub-folders: pycensus/<country>/, worldpop/, osm/, gba/, cadaster/, gtfs/, transitlos/, pygtfshandler/.
Override with ``--cache-dir`` or ``STUDY_CACHE_DIR``. Files opened while a study runs are recorded in
``cache/.usage/<study>.json``.
"""

from __future__ import annotations

import argparse
import atexit
import datetime
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]   # TransitLOSStudies/
DEFAULT_CACHE_DIR = ROOT / "cache"
ENV_VAR = "STUDY_CACHE_DIR"
STUDIES = {"city": "city_science_network", "spain": "spain", "usa": "us_counties"}
USAGE_DIR = ".usage"
ITEM_DEPTH = 2   # a dataset is the first two path components in the cache


def resolve_cache_dir(explicit: Optional[str] = None) -> Path:
    """Cache folder of the study: ``explicit``, else ``--cache-dir``, else the environment variable or the default."""
    if not explicit:  # --cache-dir on the command line (resolved at import, before the study's argparse runs)
        pre = argparse.ArgumentParser(add_help=False)
        pre.add_argument("--cache-dir", default=None)
        explicit = pre.parse_known_args(sys.argv[1:])[0].cache_dir
    chosen = explicit or os.environ.get(ENV_VAR) or os.environ.get("CITY_STUDY_CACHE_DIR")
    path = Path(chosen).expanduser().resolve() if chosen else DEFAULT_CACHE_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def pycensus_dir(cache: Path, study: Optional[str] = None) -> Path:
    """pycensus ``cache_dir`` inside ``cache`` (one for all the studies; ``study`` is accepted so a study's call does not change)."""
    return cache / "pycensus"


def worldpop_dir(cache: Path) -> Path:
    """Folder of the WorldPop rasters inside ``cache``."""
    return cache / "worldpop"


def osm_dir(cache: Path) -> Path:
    """Folder of the OSM extracts inside ``cache``."""
    return cache / "osm"


_recorded: set = set()
_hook_installed = False


def _install_usage_recorder(cache: Path, study: str) -> None:
    """Record, in ``cache/.usage/<study>.json``, the datasets of the cache this process opens (written when the process ends)."""
    global _hook_installed
    if _hook_installed:
        return
    _hook_installed = True
    prefix = str(cache) + os.sep

    def hook(event: str, args: tuple) -> None:
        """Record the cache datasets that are opened."""
        if event != "open" or not args or not isinstance(args[0], (str, os.PathLike)):
            return
        p = str(args[0])
        if p.startswith(prefix):
            parts = p[len(prefix):].split(os.sep)
            if parts[0] != USAGE_DIR:
                _recorded.add(os.sep.join(parts[:ITEM_DEPTH]))

    sys.addaudithook(hook)

    def write() -> None:
        """Save the recorded datasets at exit."""
        from geohierarchy.cache import used_namespaces   # rasters and parquet are read below the Python level

        _recorded.update("/".join(n.split("/")[:ITEM_DEPTH]) for n in used_namespaces())
        if not _recorded:
            return
        f = cache / USAGE_DIR / f"{study}.json"
        try:
            old = json.loads(f.read_text()) if f.is_file() else {}
            today = datetime.date.today().isoformat()
            old.update({k: today for k in _recorded})
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(old, indent=0, sort_keys=True))
        except OSError:
            pass

    atexit.register(write)


def link_file(src: Path, dst: Path) -> None:
    """Hard-link ``src`` to ``dst`` (copied when they are on different disks); a ``dst`` that differs is replaced."""
    if dst.exists():
        a, b = dst.stat(), src.stat()
        if (a.st_size, a.st_mtime) == (b.st_size, b.st_mtime):
            return
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def link_tree(src: Path, dst: Path) -> None:
    """:func:`link_file` for every file of a folder."""
    for f in (p for p in Path(src).rglob("*") if p.is_file()):
        link_file(f, Path(dst) / f.relative_to(src))


def link_additional_data(study_folder: Path, cache: Path) -> None:
    """Link ``<study>/additional_data/`` to where it is read: ``cache/<path>`` into the cache, ``<area>/*.gpkg`` into ``<study>/<area>/``."""
    data = Path(study_folder) / "additional_data"
    link_tree(data / "cache", Path(cache))
    for f in data.glob("*/*.gpkg"):
        link_file(f, Path(study_folder) / f.parent.name / f.name)


def apply_env(cache: Path, study: str) -> None:
    """Make ``cache`` the cache root of every package and child process, and record the datasets ``study`` uses.

    Links the study's ``additional_data/`` first (:func:`link_additional_data`).

    Args:
        cache: Cache folder.
        study: Name of the study.
    """
    from geohierarchy.cache import set_cache_root

    set_cache_root(cache)
    os.environ[ENV_VAR] = str(cache)
    link_additional_data(ROOT / STUDIES.get(study, study), Path(cache))
    _install_usage_recorder(Path(cache), STUDIES.get(study, study))
