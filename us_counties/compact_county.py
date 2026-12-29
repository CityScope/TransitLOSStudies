"""Shrinks finished county folders (``transitlos.country.compact.compact``).

    python compact_county.py <state> <geoid>
    python compact_county.py --all            # every county untouched for 30 minutes
"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
from transitlos.country.compact import compact  # noqa: E402,F401

STATES = HERE / "states"


def finished(folder: Path) -> bool:
    """True if the county results are over 30 minutes old."""
    m = folder / "results" / "metro" / "downloads" / "h3_res10.parquet"
    manifest = folder / "results" / "downloads_manifest.json"
    return m.exists() and manifest.exists() and time.time() - max(m.stat().st_mtime, manifest.stat().st_mtime) > 1800


def main() -> None:
    """Command line."""
    ap = argparse.ArgumentParser()
    ap.add_argument("state", nargs="?")
    ap.add_argument("geoid", nargs="?")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    if a.all:
        total = 0
        for f in sorted(STATES.glob("*/counties/*")):
            if f.is_dir() and finished(f):
                total += compact(f)
        print(f"freed {total / 1e9:.1f} GB", flush=True)
    else:
        sys.path.insert(0, str(HERE.parent))
        from run_state import slug
        print(compact(STATES / slug(a.state) / "counties" / a.geoid) / 1e6, "MB freed")


if __name__ == "__main__":
    main()
