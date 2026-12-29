"""Stop symbols of the feeds measured on another day than the province tables (``transitlos.country.stops``).

    python3 code/feed_stops.py        # adds them again from nothing

Then ``fit/national_score.py stops`` gives them the service of their station.
"""
from country_spec import SPAIN
from transitlos.country import stops

def main() -> None:
    """Adds the missing stops."""
    print(stops.add_missing(SPAIN), "stops added")


if __name__ == "__main__":
    main()
