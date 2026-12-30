"""Download the GTFS feeds of the Spanish National Access Point into ``cache/gtfs/spain_nap``, with a manifest.

    python nap_fetch.py [--gtfs-dir DIR] [--rounds 3] [--round-wait 1200] [--delay 2]
    python nap_fetch.py --check        # is the API key accepted

Needs an API key (``nap_es`` in ``~/.config/ptlos/api_keys.json``, or ``NAP_API_KEY``). Feeds with a zip are kept; delete the zip to refresh one.
Manifest columns and statuses: ``pyGTFSHandler.downloaders.spain.mirror``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Feeds whose newest file lost services: {feed_id: (file id in the NAP history, "all" the older file replaces it | "lost" only the lines gone are added as feed <id>_lost)}
OLDER = {
    1134: (98395, "all"),      # Madrid metro, line 3
    1526: (159365, "lost"),    # Comunitat Valenciana, the Valencia metropolitan concessions
    2069: (103983, "all"),     # Autocares Costa, 125 of 172 lines
}


def main() -> None:
    """Command line."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gtfs-dir", default=str(HERE.parent / "cache" / "gtfs" / "spain_nap"))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--round-wait", type=int, default=1200)
    ap.add_argument("--delay", type=float, default=2.0)
    ap.add_argument("--check", action="store_true", help="only test the API key")
    a = ap.parse_args()

    from pyGTFSHandler.downloaders.spain.mirror import mirror
    from pyGTFSHandler.downloaders.spain.nap import NAPDownloader

    client = NAPDownloader()
    if a.check:
        print("API status:", getattr(client._get("/TipoFichero"), "status_code", "?"), "(200 = key accepted)")
        return
    mirror(client, Path(a.gtfs_dir), OLDER, a.rounds, a.round_wait, a.delay)


if __name__ == "__main__":
    main()
