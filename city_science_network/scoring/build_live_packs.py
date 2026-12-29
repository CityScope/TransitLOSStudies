"""Rebuild the packs the pages score live, after ``build_report.py``.

    python scoring/build_live_packs.py CITY [CITY ...]

Writes ``compare/<area>.json`` and ``web/<city>/{rank,custom}_pack.bin`` with gzipped copies."""
from __future__ import annotations

import gzip
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_city_web as W  # noqa: E402
import build_compare_packs as C  # noqa: E402


def run(city: str, keep: set[str]) -> None:
    """Packs of one city; ``keep``: columns shared with another place."""
    C.run(city, keep)
    web = W.HERE / city / "web" / city
    parents, units = W.write_rank_pack(city, web)
    W.write_custom_pack(city, web, parents, units)
    for name in ("rank_pack.bin", "custom_pack.bin"):
        (web / (name + ".gz")).write_bytes(gzip.compress((web / name).read_bytes(), 9, mtime=0))


def main() -> None:
    """Run the cities of the command line."""
    shared = C.page_data.shared_columns(C.column_names(c) for c in C.CITIES if (C.HERE / c / "index.html").is_file())
    for c in sys.argv[1:]:
        run(c, shared)


if __name__ == "__main__":
    main()
