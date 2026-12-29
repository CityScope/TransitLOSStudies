"""Download the GTFS feeds of the Spanish National Access Point into ``cache/gtfs/spain_nap``, with a manifest.

    python nap_fetch.py [--gtfs-dir DIR] [--rounds 3] [--round-wait 1200] [--delay 2]
    python nap_fetch.py --check        # is the API key accepted

Needs an API key (``nap_es`` in ``~/.config/ptlos/api_keys.json``, or ``NAP_API_KEY``). Feeds with a zip are kept; delete the zip to refresh one.
``manifest.csv`` has one row per dataset; ``status`` is

* ``ok``: zip present; ``ok_expired``: zip present, its last date has passed;
* ``no_file``: the NAP lists the dataset without a file (size, stops and trips 0);
* ``error``: the feed could not be downloaded; tried again on the next run.
"""
from __future__ import annotations

import argparse
import re
import tempfile
import time
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
GTFS_ZIP = 1   # the NAP's file type "GTFS-ZIP"
# Feeds whose newest file lost services: {feed_id: (file id in the NAP history, "all" the older file replaces it | "lost" only the lines gone are added as feed <id>_lost)}
OLDER = {
    1134: (98395, "all"),      # Madrid metro, line 3
    1526: (159365, "lost"),    # Comunitat Valenciana, the Valencia metropolitan concessions
    2069: (103983, "all"),     # Autocares Costa, 125 of 172 lines
}


def slug(name: str, length: int = 40) -> str:
    """``name`` as a file name of at most ``length`` characters."""
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")[:length]


def dataset_rows(feeds: list) -> pd.DataFrame:
    """One row per NAP dataset, from the metadata of ``NAPDownloader.search_feeds``."""
    out = []
    for f in feeds:
        raw = f.raw or {}
        ds, fi = raw.get("dataset", {}), raw.get("file", {})
        org = ds.get("organizacion") or {}
        out.append({"feed_id": f.id, "name": f.name, "organization": org.get("nombre") if isinstance(org, dict) else org,
                    "modes": ";".join(t.get("nombre", "") for t in ds.get("tiposTransporte", [])),
                    "valid_from": (fi.get("fechaDesde") or "")[:10], "valid_to": (fi.get("fechaHasta") or "")[:10],
                    "updated": (fi.get("fechaActualizacion") or "")[:10], "n_stops": fi.get("numeroParadas"),
                    "n_routes": fi.get("numeroRutas"), "n_trips": fi.get("numeroViajes"), "size_bytes": fi.get("tamanio"), "url": f.download_url})
    return pd.DataFrame(out)


def existing_zip(gtfs_dir: Path, feed_id: int) -> Path | None:
    """The valid zip of a feed; an error page saved as ``.zip`` does not count."""
    return next((f for f in sorted(gtfs_dir.glob(f"{int(feed_id)}_*.zip")) if zipfile.is_zipfile(f)), None)


def fetch_one(url: str, dest: Path, headers: dict, tries: int = 4) -> tuple[bool, str]:
    """Download one zip with exponential back-off.

    Args:
        url: Address of the zip.
        dest: File to write.
        headers: Request headers (the API key).
        tries: Attempts.

    Returns:
        Whether it worked, and the last error.
    """
    err = ""
    for k in range(tries):
        try:
            with requests.get(url, headers=headers, stream=True, timeout=180) as r:
                if r.status_code == 200:
                    tmp = dest.with_suffix(".part")
                    with open(tmp, "wb") as f:
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk)
                    if zipfile.is_zipfile(tmp):
                        tmp.replace(dest)
                        return True, ""
                    tmp.unlink(missing_ok=True)
                    err = "HTTP 200 but not a zip"
                else:
                    err = f"HTTP {r.status_code}"
                if r.status_code in (400, 401, 403, 404):
                    break
        except requests.RequestException as e:
            err = type(e).__name__
        time.sleep(min(120, 5 * 2 ** k))
    return False, err


def without_file(row: dict) -> bool:
    """Whether the NAP lists the dataset without a file."""
    return not any(pd.to_numeric(row.get(c), errors="coerce") > 0 for c in ("size_bytes", "n_stops"))


def download(gtfs: Path, rows: dict, headers: dict, rounds: int, round_wait: int, delay: float) -> tuple[dict, dict]:
    """Download the datasets without a zip, in several rounds.

    Args:
        gtfs: Folder of the zips.
        rows: Dataset rows by feed id.
        headers: Request headers.
        rounds: Passes over the missing datasets.
        round_wait: Seconds between passes.
        delay: Seconds between requests.

    Returns:
        Attempts and last error by feed id.
    """
    attempts, errors = {i: 0 for i in rows}, {i: "" for i in rows}
    for n in range(1, rounds + 1):
        todo = [i for i in rows if existing_zip(gtfs, i) is None]
        print(f"round {n}: {len(todo)} datasets without a zip", flush=True)
        for i in todo:
            ok, err = fetch_one(rows[i]["url"], gtfs / f"{i}_{slug(rows[i]['name'])}.zip", headers, tries=1 if without_file(rows[i]) else 5)
            attempts[i] += 1
            errors[i] = "" if ok else err
            time.sleep(delay)
        if n < rounds and any(existing_zip(gtfs, i) is None for i in rows):
            print(f"  waiting {round_wait}s before the next round", flush=True)
            time.sleep(round_wait)
    return attempts, errors


def write_manifest(gtfs: Path, rows: dict, attempts: dict, errors: dict) -> pd.DataFrame:
    """Write ``manifest.csv`` (see the module docstring).

    Args:
        gtfs: Folder of the zips.
        rows: Dataset rows by feed id.
        attempts: Downloads tried by feed id.
        errors: Last error by feed id.

    Returns:
        The manifest.
    """
    from pyGTFSHandler.downloaders.utils.feed_bbox import write_feed_bbox

    today = date.today().isoformat()
    out = []
    for i, r in rows.items():
        z, empty = existing_zip(gtfs, i), without_file(r)
        if z:
            status = "ok_expired" if (isinstance(r.get("valid_to"), str) and r["valid_to"] and r["valid_to"] < today) else "ok"
        else:
            status = "no_file" if empty else "error"
        meta = (write_feed_bbox(str(z)) if z else None) or {"bbox": (None,) * 4, "n_stops": 0}
        box = [None if x is None else round(x, 4) for x in meta["bbox"]]
        out.append({"feed_id": i, "name": r["name"], "organization": r["organization"], "modes": r["modes"], "status": status, "size_bytes": z.stat().st_size if z else 0,
                    "valid_from": r.get("valid_from"), "valid_to": r.get("valid_to"), "updated": r.get("updated"), "file": z.name if z else "",
                    "error": "" if z else (errors.get(i) or ("NAP metadata: no file published" if empty else "")), "attempts": attempts.get(i, 0),
                    "last_attempt": today if attempts.get(i, 0) else "", "n_stops_zip": meta["n_stops"],
                    "min_lon": box[0], "min_lat": box[1], "max_lon": box[2], "max_lat": box[3]})
    df = pd.DataFrame(out).sort_values("feed_id")
    df.to_csv(gtfs / "manifest.csv", index=False)
    print(df.status.value_counts().to_dict(), "->", gtfs / "manifest.csv")
    return df


def _problem(newest: Path, older: Path) -> str:
    """``older_version_problem`` of two zips."""
    from pyGTFSHandler.utils.lost_lines import older_version_problem

    with tempfile.TemporaryDirectory() as tmp:
        folders = []
        for i, path in enumerate((newest, older)):
            with zipfile.ZipFile(path) as z:
                z.extractall(Path(tmp) / str(i))
            folders.append(next((Path(tmp) / str(i)).rglob("stops.txt")).parent)
        return older_version_problem(*folders)


def add_older(gtfs: Path, manifest: pd.DataFrame, headers: dict, base_url: str) -> pd.DataFrame:
    """Download the files of :data:`OLDER` to ``older/`` and point the manifest to them.

    Args:
        gtfs: Folder of the zips.
        manifest: Table of :func:`write_manifest`.
        headers: Request headers.
        base_url: Address of the NAP's API.

    Returns:
        The manifest, also written to ``manifest.csv``.
    """
    (gtfs / "older").mkdir(exist_ok=True)
    m = manifest.astype({"feed_id": object})
    for feed, (file_id, use) in OLDER.items():
        z = gtfs / "older" / f"{feed}_{file_id}.zip"
        if not zipfile.is_zipfile(z):
            ok, err = fetch_one(f"{base_url}/Fichero/historico/descarga/{file_id}", z, headers)
            if not ok:
                raise RuntimeError(f"NAP file {file_id} of feed {feed}: {err}")
            time.sleep(1)
        why = _problem(gtfs / m.loc[m["feed_id"] == feed, "file"].iloc[0], z)
        if why:
            raise RuntimeError(f"NAP file {file_id} cannot replace feed {feed}: {why}")
        new = m[m["feed_id"] == feed].assign(file=f"older/{z.name}", size_bytes=z.stat().st_size, status="ok_expired")
        m = pd.concat([m, new.assign(feed_id=f"{feed}_lost")]) if use == "lost" else pd.concat([m[m["feed_id"] != feed], new])
    m.to_csv(gtfs / "manifest.csv", index=False)
    return m


def main() -> None:
    """Command line."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gtfs-dir", default=str(HERE.parent / "cache" / "gtfs" / "spain_nap"))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--round-wait", type=int, default=1200)
    ap.add_argument("--delay", type=float, default=2.0)
    ap.add_argument("--check", action="store_true", help="only test the API key")
    a = ap.parse_args()

    from pyGTFSHandler.downloaders.spain.nap import NAPDownloader

    client = NAPDownloader()
    if a.check:
        print("API status:", getattr(client._get("/TipoFichero"), "status_code", "?"), "(200 = key accepted)")
        return
    gtfs = Path(a.gtfs_dir)
    gtfs.mkdir(parents=True, exist_ok=True)
    meta = dataset_rows(client.search_feeds(region=[], transport_type=[], organization=[], keep="newest", file_type=GTFS_ZIP))
    meta.to_csv(gtfs / "nap_feeds.csv", index=False)
    rows = {int(r["feed_id"]): r for r in meta.to_dict("records")}
    manifest = write_manifest(gtfs, rows, *download(gtfs, rows, client.headers, a.rounds, a.round_wait, a.delay))
    add_older(gtfs, manifest, client.headers, client.BASE_URL)


if __name__ == "__main__":
    main()
