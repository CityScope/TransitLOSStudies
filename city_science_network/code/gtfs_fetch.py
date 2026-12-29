"""Fetch or rebuild each city's GTFS feeds, WorldPop raster and OSM extract when missing (used by `run_all.py`).

Sources: Mobility Database ids (`gtfs_mdb_feeds.json`), agency URLs, gtfs.de, Israel MoT, and
`additional_data/gtfs/` for the feeds nobody publishes (Andorra, Shanghai, Concepción) or that need an account (Taipei).
API keys come from the user's `api_keys.json`. A download gives the current snapshot of a feed.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
ADDITIONAL_DATA = ROOT / "additional_data"      # hand-made feeds and files a person downloaded
MDB_FEEDS = Path(__file__).resolve().parent / "gtfs_mdb_feeds.json"

URL_FEEDS = {
    "hamburg": ("latest", "https://download.gtfs.de/germany/free/latest.zip"),
    "beerseba": ("israel_mot", "https://gtfs.mot.gov.il/gtfsfiles/israel-public-transportation.zip"),
}
# Agency URLs fetched besides the Mobility Database ids, whose archived copies expire.
EXTRA_URL_FEEDS = {
    "san_francisco": [("sfmta_muni", "https://muni-gtfs.apps.sfmta.com/data/muni_gtfs-current.zip"),
                      # Metro-area operators missing from the Mobility Database ids.
                      ("goldengate_transit", "https://realtime.goldengate.org/gtfsstatic/GTFSTransitData.zip"),
                      ("lavta_wheels", "https://storage.googleapis.com/storage/v1/b/mdb-latest/o/us-california-livermore-amador-valley-transit-authority-gtfs-64.zip?alt=media"),
                      ("union_city_transit", "https://storage.googleapis.com/storage/v1/b/mdb-latest/o/us-california-union-city-transit-gtfs-628.zip?alt=media"),
                      ("smart_rail", "https://storage.googleapis.com/storage/v1/b/mdb-latest/o/us-california-sonoma-marin-area-rail-transit-smart-gtfs-815.zip?alt=media"),
                      ("ace_rail", "https://storage.googleapis.com/storage/v1/b/mdb-latest/o/us-california-altamont-corridor-express-gtfs-1133.zip?alt=media"),
                     ],
    # Euskotren from Open Data Euskadi: the Mobility Database copy lags.
    "gipuzkoa": [("renfe_alta_velocidad", "https://ssl.renfe.com/gtransit/Fichero_AV_LD/google_transit.zip"),
                 ("euskotren", "https://opendata.euskadi.eus/transport/moveuskadi/euskotren/gtfs_euskotren.zip")],
}
HAND_MADE = {"andorra": ("ena_manual_reconstruction",), "shanghai": ("shanghai_metro_area",), "concepcion": ("gran_concepcion",), "taipei": ("tdx_bus", "trtc_metro")}     # cities whose feeds are only in additional_data/gtfs


def _norm(s: str) -> str:
    """Feed name without hyphens, lower case."""
    return s.replace("-", "").lower()


def _has_feed(gtfs: Path, name: str) -> bool:
    """Whether a feed folder (with stops.txt) named `name` -- or, for catalog ids, starting with it -- exists."""
    return any((d / "stops.txt").is_file() and _norm(d.name).startswith(_norm(name)) for d in gtfs.glob("*") if d.is_dir())


def _download(url: str, dest: Path) -> None:
    """Stream a URL to a file through a `.part` temporary."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.replace(dest)


def _fetch_url_zip(gtfs: Path, folder: str, url: str) -> None:
    """Download a feed zip and extract it to `gtfs/<folder>/`."""
    zip_path = gtfs / f"{folder}.zip"
    print(f"[gtfs] downloading {url}", flush=True)
    _download(url, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(gtfs / folder)
    zip_path.unlink()


def _fetch_mdb(gtfs: Path, ids: list[str]) -> None:
    """Download Mobility Database feeds by id."""
    from pyGTFSHandler.downloaders.mobility_database import MobilityDatabaseDownloader

    dl = MobilityDatabaseDownloader()
    feeds = []
    for fid in ids:
        raw = dl._authorized_request("GET", f"{dl.GTFS_FEEDS_ENDPOINT}/{fid}")
        meta = dl._to_feed_metadata(raw)
        if meta is not None:
            feeds.append(meta)
    dl.download_feeds(feeds, str(gtfs), overwrite=False, unzip=True)


def restore_feeds(gtfs: Path) -> None:
    """Put the feeds of `additional_data/gtfs/<city>/` in `<city>/gtfs/`.

    Folders are linked; archives (`<feed>.zip` or numbered parts) are extracted when `gtfs/<feed>/` is missing.
    """
    arch = ADDITIONAL_DATA / "gtfs" / gtfs.parent.name
    if not arch.is_dir():
        return
    for d in sorted(p for p in arch.iterdir() if p.is_dir()):
        link_tree(d, gtfs / d.name)
    names = {p.name.split(".zip")[0] for p in arch.iterdir() if ".zip" in p.name}
    for name in sorted(names):
        if (gtfs / name).is_dir() and any((gtfs / name).iterdir()):
            continue
        parts = sorted(arch.glob(f"{name}.zip.[0-9][0-9][0-9]"))
        zpath = arch / f"{name}.zip"
        tmp = None
        if parts:
            tmp = arch / f".{name}.joined.zip"
            with open(tmp, "wb") as out:
                for p in parts:
                    out.write(p.read_bytes())
            zpath = tmp
        elif not zpath.is_file():
            continue
        flat = _is_flat_feed(zpath)
        with zipfile.ZipFile(zpath) as zf:      # a zip that holds the feed's folder is extracted next to it
            zf.extractall(gtfs / name if flat else gtfs)
        if tmp is not None:
            tmp.unlink()
        print(f"[gtfs] restored {gtfs.parent.name}/{name} from additional_data", flush=True)


def _is_flat_feed(zpath: Path) -> bool:
    """Whether the zip has the GTFS files at its root."""
    with zipfile.ZipFile(zpath) as zf:
        return any(n == "routes.txt" or n == "stops.txt" for n in zf.namelist())


def ensure_gtfs(key: str) -> bool:
    """Make sure `<key>/gtfs/` has its feeds; fetch/build whatever is missing. Returns False if the city can't run."""
    gtfs = ROOT / key / "gtfs"
    gtfs.mkdir(parents=True, exist_ok=True)
    restore_feeds(gtfs)
    try:
        if key in HAND_MADE:
            missing = [f for f in HAND_MADE[key] if not _has_feed(gtfs, f)]
            if missing:
                print(f"[gtfs] {key}: {missing} not in {ADDITIONAL_DATA / 'gtfs' / key}; hand-made feeds, nobody publishes them", flush=True)
                return False
        elif key in URL_FEEDS:
            folder, url = URL_FEEDS[key]
            if not _has_feed(gtfs, folder):
                _fetch_url_zip(gtfs, folder, url)
        else:
            ids = json.loads(MDB_FEEDS.read_text())[key]
            missing = [i for i in ids if not _has_feed(gtfs, i)]
            if missing:
                print(f"[gtfs] {key}: downloading {len(missing)}/{len(ids)} Mobility Database feeds", flush=True)
                _fetch_mdb(gtfs, missing)
            for folder, url in EXTRA_URL_FEEDS.get(key, []):
                if not _has_feed(gtfs, folder):
                    _fetch_url_zip(gtfs, folder, url)
    except Exception as exc:  # noqa: BLE001 -- run_all.py skips the city
        print(f"[gtfs] {key}: could not obtain GTFS: {exc!r}", flush=True)
        return False
    return True


# WorldPop raster and OSM extract of each city.
from studytools.cache import link_tree  # noqa: E402
from studytools.cache import osm_dir  # noqa: E402
from studytools.cache import resolve_cache_dir  # noqa: E402
from studytools.cache import worldpop_dir  # noqa: E402
from studytools.inputs import WORLDPOP_URL  # noqa: E402
from studytools.inputs import fetch_file as _fetch_file  # noqa: E402
#: Geofabrik path per `CityConfig.pbf_filename`: the automatic choice can be all of Europe.
GEOFABRIK_PBF = {
    "us_massachusetts.osm.pbf": "north-america/us/massachusetts-latest.osm.pbf",
    "northern_california.osm.pbf": "north-america/us/california/norcal-latest.osm.pbf",
    "mexico.osm.pbf": "north-america/mexico-latest.osm.pbf",
    "spain_paisvasco.osm.pbf": "europe/spain/pais-vasco-latest.osm.pbf",
    "canada_ontario.osm.pbf": "north-america/canada/ontario-latest.osm.pbf",
    "andorra.osm.pbf": "europe/andorra-latest.osm.pbf",
    "germany.osm.pbf": "europe/germany-latest.osm.pbf",
    "taiwan.osm.pbf": "asia/taiwan-latest.osm.pbf",
    "china.osm.pbf": "asia/china-latest.osm.pbf",
    "israel_and_palestine.osm.pbf": "asia/israel-and-palestine-latest.osm.pbf",
    "chile.osm.pbf": "south-america/chile-latest.osm.pbf",
}


def ensure_inputs(key: str) -> bool:
    """Make sure the city's WorldPop raster and OSM extract (in the shared study cache) are on disk; False if one can't be fetched."""
    from code.city_config import CITY_CONFIGS

    cfg = CITY_CONFIGS[key]
    try:
        tif = worldpop_dir(resolve_cache_dir()) / cfg.worldpop_filename
        if not tif.is_file():
            iso = cfg.worldpop_filename.split("_")[0]
            print(f"[inputs] {key}: downloading WorldPop raster {tif.name}", flush=True)
            _fetch_file(WORLDPOP_URL.format(ISO=iso.upper(), iso=iso), tif)
        pbf = osm_dir(resolve_cache_dir()) / cfg.pbf_filename
        if not pbf.is_file() and cfg.pbf_filename in GEOFABRIK_PBF:
            print(f"[inputs] {key}: downloading OSM extract {pbf.name}", flush=True)
            _fetch_file("https://download.geofabrik.de/" + GEOFABRIK_PBF[cfg.pbf_filename], pbf)
    except Exception as exc:  # noqa: BLE001
        print(f"[inputs] {key}: could not obtain inputs: {exc!r}", flush=True)
        return False
    return True
