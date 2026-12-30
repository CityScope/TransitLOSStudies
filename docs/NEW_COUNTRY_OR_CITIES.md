# Adding a source, a country or a list of cities

For a person or an AI agent who must (1) add a **data source** (transit feeds, census, buildings), (2) build the **fixed map and the
scoring map of a new country**, or (3) build a **new list of cities** like the city science study. It says what to read, in
which order, and which existing study to copy. The detail of each package lives in that package's own guides; this page ties them
together. Paths are relative to the root of each repository (`TransitLOSStudies`, `pyCensus`, `pyGTFSHandler`, `transitLOS`,
`UrbanAccessAnalyzer`, `geohierarchy`).

If you only need one area (a city, a metro area or a drawn shape), you need none of this: use
[the transitLOS example](https://colab.research.google.com/github/CityScope/transitLOS/blob/main/examples/transit_level_of_service.ipynb).

## 0. Rules that apply to everything

1. **Never fabricate data.** Every number comes from a file or an API you opened. Check a new source against a known total (the agency's
   published population, the number of stops an agency reports) before using it. An HTTP 200 can be an HTML error page.
2. **Most local source first.** An input comes from the most local source that covers the area: city or region, then country, then the
   worldwide fallback (WorldPop, Mobility Database, Transitland). A worldwide source is never used where a local one exists.
3. **Sub-municipal data** where it exists (block, enumeration area, grid cell, statistical area). Municipality-only data is a last resort,
   and elections are always below the county (precinct or polling place), on the official electoral districts.
4. **Keep the original column names** of a source (`acs5_povertyBelow100`) and add the shared name next to it, not instead of it.
5. **Layers.** `geohierarchy` < `pyCensus` and `pyGTFSHandler` < `UrbanAccessAnalyzer` < `transitLOS` < the studies. A package depends only
   on the ones below it. Shared code goes in the lowest layer that needs it. A study never imports another study; what two studies share
   goes in `tools/studytools/`.
6. **Shared cache.** Downloads go to the shared cache (`cache/`, or `STUDY_CACHE_DIR`), never into a package or the repository.
7. **Public repository.** Commit code, docs and small settings. Inputs no script can download go in the study's untracked `additional_data/`, listed in its README. Never commit API keys, local paths,
   notes about a machine or about hosting (keep those as `*.local.md`, which `.gitignore` excludes), or large files (the pre-commit hook
   `tools/check_large_files.py` refuses over 10 MB).
8. **API keys** live in one file, `~/.config/ptlos/api_keys.json`, or in environment variables; each package resolves them
   (`pygeofeatures.api_keys.resolve_api_key`, `pyGTFSHandler.downloaders.utils.config.get_api_key`). Add a key's name and where to sign up to
   that package's `api_keys.example.json`.
9. **Memory.** The builds are heavy. Run them in memory-capped processes (`python -m transitlos.country.memsched` schedules jobs by free memory and records each
   job's peak in a JSON file next to the study); a plain parallel pool can take the machine down.
10. Test without network (a saved or hand-made answer) and run the study's checks (section 6).

## 1. Adding a data source

### 1a. Transit feeds (pyGTFSHandler)

Read, in this order:

1. `CONTRIBUTING.md`, section 5: the interface every downloader implements and where it goes.
2. `docs/methodology/new_area_gtfs_agent_guide.md`: how to find, check and add the feeds of a new area (official portals, what to do
   when feeds are missing, API-key table).
3. `pyGTFSHandler/downloaders/base.py` (`BaseGTFSDownloader`: `search_feeds` returns metadata only, `download_feeds` downloads) and
   `pyGTFSHandler/downloaders/utils/` (`config.py` keys, `aoi.py` area to bounding box, `models.py` `GTFSFeedMetadata`, `download.py`,
   `http.py`, `naming.py`, `coverage_check.py`, `dates.py`).
4. A worldwide catalog as a model: `downloaders/mobility_database_catalog.py` (no key) and `downloaders/transitland.py` (key).
   A national portal as a model: `downloaders/usa/ntd.py` (`NTDDownloader`, by state) and `downloaders/spain/nap.py` (`NAPDownloader`, by
   province, key).
5. A newer file of a feed can lack lines that still run: compare it with older ones ([how Spain does it](spain_feeds.md)).
6. For feed problems after download (missing service dates, frequencies, directions): `pyGTFSHandler/feed.py` and
   `pyGTFSHandler/models/` (`calendar.py`, `frequencies.py`, `stop_times.py`, `shapes.py`), and `docs/methodology/*.md`.

Then plug the downloader into the studies:

* A country study: the study's own GTFS stage (`us_counties/consolidate_feeds.py`; Spain's `spain/nap_fetch.py`,
  `spain/unpack_gtfs.py` and `spain/code/gtfs_operators.py`).
* A city list: `city_science_network/code/gtfs_fetch.py`, `gtfs_audit.py` (analysis dates), `check_missing_transit.py`, and the
  per-city folders `gtfs/`, `additional_data/gtfs/<city>/` (hand-made feeds, and feeds that disappear online, each hand-made one with an `ASSUMED.md` saying what was assumed).

### 1b. Census and other area data (pyCensus)

Read, in this order:

1. `docs/AGENT_GUIDE_NEW_CITY_OR_COUNTRY.md`: the hard rules, what exists, the resolution classes, the manual-download table, step by
   step for a new city or country.
2. `CONTRIBUTING.md`: where a census, worldwide or building (cadaster) source goes and what its loader returns.
3. `docs/SCHEMAS.md`: what every schema file must contain. `docs/GLOBAL_CENSUS_COLUMNS.md`: every shared (global) column and which
   country source supplies it.
4. Code to copy from: a small country, `src/pycensus/census/countries/andorra/` or `taiwan/` (geography, constants, `schema/`, one
   loader per source); a big API-based one, `countries/usa/` (`acs5`, `dhc`, `lodes_wac`, `religion`, `housing`, `elections`,
   `elections_precinct`); a file-based one, `countries/spain/`; EU-wide grids in `countries/eu/`.
5. Shared machinery: `src/pycensus/census/global_schema.json` (shared columns), the `children` of the global schema (local to global names, through the topic schemas),
   `derived_columns.py`, `elections_common.py`, `resolution.py` (every source declares `low`, `normal` or `high`), `api_keys.py`, and the
   building sources in `src/pycensus/cadaster/` (`SOURCES` and `BY_COUNTRY` in its `__init__.py`).

Then wire it into the studies. This is the step most often forgotten, because the pipeline dispatches by country:

* `tools/studytools/config.py`: `CityConfig` (one per study area) and `_census_supported(country, census_module)`, which decides
  whether a country uses a census or only WorldPop.
* `tools/studytools/pipeline/census_join.py`: `_join_census` dispatches on the country (USA, Mexico, Chile, Canada, Germany, Israel, Taiwan, Basque
  Country ...), `_join_race` and `_join_jobs` add the decennial census and the jobs; each country has a `*_KEEP_COLUMNS` set and a
  loader function. Add your country's branch and its keep columns here, and check the census-population step
  (`_census_population_polygons`): the finest level with a population count is what the built-surface
  population and the population map are calibrated to.
* A source that can be left out of a download (the notebook's "census sources" step) is a family in `CityConfig.census_skip`.

### 1c. Other inputs

Streets: OpenStreetMap extracts through `UrbanAccessAnalyzer` (`osm_io.py`, Geofabrik). Population fallback and buildings:
`pycensus.demography.population.worldwide` (WorldPop, GlobalBuildingAtlas). Urban areas: `pycensus.geometry.census_units.worldwide.un_metro_areas` (UN functional
urban areas and urban centres). Scoring: `transitLOS` (`src/transitlos/scoring/`, `access/level_of_service.py`).

## 2. The country maps

Start from `spain/` (one unit = a province) and follow section 3. `us_counties/` (one unit = a county) shows how to handle many agencies per
state: one folder of feeds for the whole country, and hand-checked lists in `additional_data/`.

## 3. The scoring map of a new country

The map scores the country in the browser from each station's service (headway, speed, mode) and the walking distance to it, so that the
user can change the curves or edit routes. The steps are in the library (`transitlos.country`), one processing unit (province, county,
canton) at a time; the study only describes its country. **Copy `spain/`**.

1. `code/country_spec.py`: one `CountrySpec` (`transitlos/country/spec.py` explains every field): the pyCensus key of the country, the first
   level of every unit, the names of the four levels, how ids contain their parents (`section_digits`, `unit_digits`; leave them out when
   they do not, and give the tables the columns `unit`, `municipality`, `district`), the season of the feeds, the search reach, the metric
   projection, and where the page opens. Level names and the ISO code come from `pyCensus/src/pycensus/geometry/census_units/regions/<country>/schema.json`.
2. `data/`: `unit_geometry.geoparquet` (`GEOID`, `name`, polygon of every unit) and `gtfs_dirs/` (one folder per unpacked feed).
3. `run_provinces.py`: a few lines that call `studytools.country_run.main` with the description, the ISO3 code and the WorldPop file;
   `all` runs every phase under the memory scheduler. Then `fill_levels.py`.
4. `build_spain_map.py`: calls `transitlos.country.build.build`. The scorings of the page (`presets`) can be the literature one alone; a
   survey of transit use (`ranking`), a fit (`after_scoring`) and the R2 table are optional.
5. Optional, the fit to observed transit use: `spain/fit/` (its README has the order; the method, its tests and the check with invented curves: transitLOS `docs/guide/fitting.md`). `transitlos.transit.missing_services` finds the
   places whose services are missing from the feeds; they must not count in a fit.

`transitLOS/tests/test_country_module.py` runs the steps on a small made-up country and shows the tables they need.

## 4. A new list of cities (the city science study)

`city_science_network/` takes a list of cities, each from its feeds, census and OpenStreetMap, and builds a fixed map and a map
for each, plus a combined map. Each city is a folder with `aoi.gpkg` (the processing area), `core.gpkg` (the urban centre), `gtfs/`
(its feeds), `results/` (everything computed) and `map.html`.

To add a city:

1. **Area.** `areas.py` writes the metro area (`aoi.gpkg`) and core (`core.gpkg`) from the UN functional urban area and urban
   centre containing a point; add the city's point to `POINTS`. Where a city is better defined otherwise (a province, a country), keep your
   own file and list it in the script's keep lists.
2. **Config.** One `CityConfig` in `code/city_config.py`: `key`, `display_name`, `geocode_name`, `country` (ISO3), `census_states` (US),
   `pbf_filename` (the Geofabrik extract), `worldpop_filename`, and the flags the city needs (`stops_per_feed` when the feeds' calendars
   differ, `census_module` for a regional census, `exclude_cells_touching_country_border`...). Every value is a fact about the city.
3. **Feeds.** Download with the downloaders of 1a into `<city>/gtfs/`; keep feeds that may vanish, and the ones built by hand (with an
   `ASSUMED.md`), in `additional_data/gtfs/<city>/`, and their programs in `additional_data/feed_builders/`. `transitlos.transit.day_audit` checks the analysis dates, `code/check_missing_transit.py`
   looks for transit the feeds miss.
4. **Census.** If the country is new to pyCensus, add it (1b) and wire it (section 1b, the second list).
5. **Run.** Add the city to `CITIES` in `run_all.py`; `python run_all.py <city>` builds it under the memory scheduler and checks the map.
6. **Map.** `scoring/run_city.py <city>` (station profiles, street search, cell and station table of `transitlos.scoring`; the hexagons that count follow "Which hexagons count" of
   transitLOS `docs/guide/scoring.md`: it writes the water of the city to `results/water.parquet`; a country gives `water_files` and `buildings_cache` in its `CountrySpec`) then
   `scoring/build_city_web.py <city>` (the map with its editor, from `transitLOS/src/transitlos/web/frontend/`). Read `scoring/README.md`.
7. **Observed transit use** (only to fit and test scores): add a loader to `scoring/outcomes.py` that returns one row per unit of the finest
   published geography with the transit share, the commuters or trips behind it and the survey sample; then `scoring/build_fit_data.py`
   and `scoring/build_cities_data.py`, and `scoring/cities_fit.py` fits all cities (`transitlos.fit.cities`); how far the service around counts and whether the city has a base are tested there (transitLOS `docs/guide/fitting.md`). Use units coarse enough for the survey (a few dozen surveyed
   people per unit at least).
   `scoring/share_points.py` then writes `share_points.json`, the dots (one per unit used in the fit) of the graph "transit share by level of
   - Services missing from the feeds: `transitlos.country.services.signs(spec, extracts)` compares the feeds, each on its own best day, with the bus lines and stops mapped in OpenStreetMap, for every municipality with or without a survey; `country.ranking.add_shares` marks them and leaves their observed share in place. Surveys that publish larger areas only go in its `coarse` argument.
   - The ranking has the UN metropolitan areas and urban cores by itself (`map.metro_areas.write_un_areas`, called by `country.chunks`). With `official_metro=True` in the country's `CountrySpec` the metropolitan areas are the official ones (Europe: the functional urban areas of the statistics offices and Eurostat, from observed commuting; Spain).
   service"; for a country `transitlos.country.share_points` does the same.

For a **different list of cities** that should not be mixed with these, copy `city_science_network/` to a new study folder, empty its
city folders, and change `CITIES`, `code/city_config.py` and the city points in `areas.py`. Do not import code from
`city_science_network`: what is general belongs in `tools/studytools/`.

## 5. Where things are, in one table

| Need | Read |
|---|---|
| a new feed source | `pyGTFSHandler/CONTRIBUTING.md`, `downloaders/base.py`, `downloaders/usa/ntd.py` |
| a new census country or source | `pyCensus/docs/AGENT_GUIDE_NEW_CITY_OR_COUNTRY.md`, `pyCensus/CONTRIBUTING.md`, `SCHEMAS.md` |
| how a country's census reaches the pipeline | `tools/studytools/config.py`, `pipeline/census_join.py` |
| the per-area pipeline | `tools/studytools/pipeline/` (`run_city_study`), `params.py`, `inputs.py`; stop scoring: `transitlos.scoring.feed_scoring` |
| the scoring | `transitLOS/src/transitlos/scoring/`, `access/level_of_service.py` |
| a country map | `transitLOS/src/transitlos/country/`, `spain/code/country_spec.py`, `spain/build_spain_map.py`, `tools/studytools/country_run.py` |
| a list of cities | `city_science_network/code/city_config.py`, `run_all.py`, `run_city.py`, `scoring/README.md` |
| the map pages | `transitLOS/src/transitlos/map/`, `fancymaps/src/fancymaps/map/`, `transitLOS/src/transitlos/web/frontend/` |

## 6. Before you call it done

* The package tests: `python -m pytest` in each package you touched (they run without network); in `tools/`, `city_science_network/`
  for the studies.
* A known-total check of every new source (population, households or stops against an independent figure).
* `city_science_network/run_all.py` ends with `transitlos.checks.map_data` (the data files of a map) and `fancymaps.testing` (the page opens and
  draws, with a screenshot; needs Playwright). Both must pass.
* One memory-capped run of the smallest unit end to end before the whole country or list.
* Nothing in the commit that is a key, a local path, a machine or hosting note, or a file over 10 MB. Docs for a new package
  module build with `mkdocs build --strict` in that package.
