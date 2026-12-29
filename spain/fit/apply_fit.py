"""Puts a fit's scores into the province tables (``transitlos.country.columns.apply_scores``).

    python3 fit/apply_fit.py <tag> [province ...]       # after ``national_score.py cells``; safe to repeat
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from country_spec import SPAIN  # noqa: E402
from transitlos.country import columns  # noqa: E402

def main() -> None:
    """Applies the fit to the provinces on the command line."""
    for code in SPAIN.finished(sys.argv[2:]):
        columns.apply_scores(SPAIN, code, sys.argv[1])
        print(code, "applied", flush=True)


if __name__ == "__main__":
    main()
