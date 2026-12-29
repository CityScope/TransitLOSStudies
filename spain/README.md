# Spain map

One run per province (52, each with a 25 km margin cut at the border), then one national map.

| Step | Command | Writes |
|---|---|---|
| 1. Feeds | `python nap_fetch.py`, `python unpack_gtfs.py`, `python code/gtfs_operators.py` | `../cache/gtfs/spain_nap/`, `data/gtfs_dirs/`, `data/*.csv` |
| 2. Provinces | `python run_provinces.py` | `provinces/<code>/` |
| 3. Score fit | see [fit/README.md](fit/README.md) | `fit/results/` |
| 4. Costs, scenarios | `python network_costs.py`, `python scenarios.py` | `data/` |
| 5. Map | `python build_spain_map.py` | `map_out/` |

Settings: `code/country_spec.py`. Feeds: only the Spanish National Access Point, with an API key. Five feeds use an older file because the newest lost services: [list and method](../docs/spain_feeds.md).

Two feeds with the same route are one service, except where Spanish law allows competitors: coaches that leave Spain and high-speed trains (`code/competition.py`).

## `additional_data/` (required, not in the repository)

Made or checked by hand. No script can download it, and without it the study does not run.

| File | What |
|---|---|
| `province_geometry.geoparquet` | provinces, cut at the border |
| `fit/survey_pairs.csv` | surveys that describe the same place |
| `fit/units_all_trips.csv` | survey areas whose shares cover all trips |
