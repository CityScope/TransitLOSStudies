# Contributing

## What belongs here

Only what is true of one study: its places, sources, settings, runners and hand-made data. Everything another area could use goes in a package.

`geohierarchy` < `pygeofeatures` | `fancymaps` < `pyCensus` | `pyGTFSHandler` < `UrbanAccessAnalyzer` < `transitLOS` < **`TransitLOSStudies`**

| You are writing | It goes in |
|---|---|
| H3, area or cache code | geohierarchy |
| OpenStreetMap or other geographic features | pygeofeatures |
| a census, land-use, building or travel-survey source | pyCensus |
| a map layer, panel or page part without transit | fancymaps |
| a feed downloader, feed repair or service metric | pyGTFSHandler |
| streets, isochrones, access | UrbanAccessAnalyzer |
| score, fit, scenario, cost, transit map | transitLOS |
| code two studies use and no package can hold | `tools/studytools/` |
| the list of places, their sources and settings | the study folder |

Each package has its own `CONTRIBUTING.md`. A study never imports another study. Packages never import from here.

## Structure

| Path | What |
|---|---|
| `city_science_network/` | 11 cities: one fixed list of places, one map each and a combined map |
| `spain/` | a whole country, one unit per province, one map |
| `us_counties/` | a whole country, one unit per county, one map per state |
| `tools/studytools/` | per-area pipeline, shared settings, cache, memory-capped runner |
| `tools/tests/` | tests of `studytools` |
| `checks/` | checks of a finished map |
| `docs/`, `mkdocs.yml` | the site |
| `cache/` | downloads of every study, untracked |

## A study

### Files

| File | Required | What |
|---|---|---|
| `README.md` | yes | purpose, commands in order, table of `additional_data/` |
| `run_*.py` | yes | one command per step; `python run_all.py` or `run_provinces.py all` runs everything |
| `code/` | yes | settings (`city_config.py` or `country_spec.py`) and code of this study only |
| `scoring/` or `fit/` | if it fits a score | thin runners of `transitlos.fit`, and the observed transit use |
| `<fit folder>/results/<name>.json` | if it fits a score | the final fit: the only result that is tracked |
| `tests/` | if it has logic of its own | small synthetic data, no network, no `additional_data/` |
| `additional_data/` | if any input is hand-made | see below; untracked |
| output folders (`<city>/`, `provinces/`, `states/`, `data/`, `map_out/`) | | untracked; add them to `.gitignore` |

### Data: three kinds

| Kind | Where | Tracked |
|---|---|---|
| A script can download it | `cache/`, through a package downloader | no |
| Made by hand, or only a person can obtain it (login, browser check, reconstructed feed, checked list) | `<study>/additional_data/` | no |
| Written by the code | the output folders | no, except the final fit |

- Without `additional_data/` the study cannot be reproduced: its entry point calls `studytools.inputs.require_additional_data(study_folder)`, which stops at once.
- Each file in it has a line in the study's README: what it is, where it came from.
- Feeds go in `additional_data/gtfs/<place>/`. A reconstructed feed has an `ASSUMED.md` and ids starting with `assumed_`. Its builder goes in `additional_data/feed_builders/`.

### New country

1. Add its census, geometry and feeds to pyCensus and pyGTFSHandler.
2. Copy `spain/`. Fill `code/country_spec.py` (`transitlos.country.spec.CountrySpec`).
3. Run one small unit under a memory cap, check it, then all.
4. Build the page with `transitlos.country.build`.

### New list of cities

1. Copy `city_science_network/` without its city folders.
2. Change `CITIES` in `run_all.py`, the configurations in `code/city_config.py` and the points in `areas.py`.
3. `python run_all.py --dry-run`, then one city, then all.

### One more city

Add its point in `areas.py`, its `CityConfig`, its feeds in `code/gtfs_fetch.py` and its name in `CITIES`.

Every step in detail: [docs/NEW_COUNTRY_OR_CITIES.md](docs/NEW_COUNTRY_OR_CITIES.md).

## Standards

### Only in the studies

- General code goes down to its package, with its test, and the study imports it.
- `code/` holds settings and what is true of this study only; the `run_*.py` files only read arguments and call.
- The most local source first, below the municipality where it exists. OpenStreetMap from extracts, not Overpass.
- Heavy steps under a memory cap: `python -m studytools.memsched`.

<!-- shared standards: the same text in every repository -->

### Organising modules

- One folder per topic, one purpose per file. A name says what is inside: `h3_convolution.py`, not `helpers2.py`.
- Folders inside a package are layers too: general modules never import the specific ones, and no two modules import each other.
- `__init__.py` is the facade: a docstring that lists the modules, the public imports and `__all__`. No logic.
- Public functions first in the file, private helpers (`_name`) next to the function that uses them. Another module never imports a `_name`: make it public or move it.
- Keep apart: reading and downloading, computing, drawing, writing. Computing functions take tables and return tables.
- Country, city or source differences are data (a schema, a table, a settings object), not `if country == ...` in general code.
- A file near 1,000 lines becomes a folder with one file per topic and the same public names.
- New module: code file, its line in the facade, its test file, its docs. Then its row in *Structure* above.

### Code

| Topic | Practice |
|---|---|
| Size | files under about 1,000 lines, functions under about 100; a function does one thing |
| Names | full words in `snake_case`, classes in `CamelCase`, constants in `UPPER_CASE`; the unit at the end: `radius_m`, `headway_min`, `area_km2` |
| Types | on every argument and return value |
| Arguments | explicit, with safe defaults; more than about 6: a dataclass; never a mutable default |
| State | no global that changes; no environment variable, file or network read at import |
| Errors | fail early with a message that names the value and what was expected; never `except: pass`; catch only the error you expect |
| Missing data | absent or null, never 0 and never invented |
| Tables | Polars first, lazy or by columns; pandas only where a library needs it (GeoDataFrames); no Python loop over rows |
| Geometry | the coordinate system is explicit; distances and areas in a metric one, never in degrees |
| Buffers on cells | convolution on H3 (`geohierarchy.h3_convolution`), not geometric buffers |
| Speed | measure before optimising; GPU and compiled code optional, with a CPU path that gives the same numbers |
| Memory | process by chunks; write a table to a temporary name and rename it, so an interrupted run leaves no broken file |
| Randomness | a fixed seed as an argument |
| Messages | `logging` or `warnings` in library code; `print` only in scripts |
| Reuse | search this package and the ones below first; one implementation of each thing |
| Refactors | same results before and after; change every caller, leave no alias, wrapper or commented-out code |
| Paths and cache | `pathlib`; cache folder from an argument, an environment variable or a temporary folder; nothing hard-coded |
| Web | at least 0.5 s between calls, cached, with retries; stop when a site refuses |
| Dependencies | in `pyproject.toml`, heavy or rare ones as an extra imported inside the function; `uv.lock` updated |

Check: `uvx ruff check --select E9,F <changed files>` gives no new error.

### Docstrings and comments

Every module, class and public function has a Google docstring; private ones, one line.

```python
def walk_time(distance_m: float, speed_kmh: float = 5.0) -> float:
    """Minutes to walk a distance.

    Args:
        distance_m: Distance along the street, in metres.
        speed_kmh: Walking speed, in km/h.

    Returns:
        Time in minutes.

    Raises:
        ValueError: ``speed_kmh`` is not positive.
    """
    if speed_kmh <= 0:
        raise ValueError(f"speed_kmh must be positive, got {speed_kmh}")
    return 60 * distance_m / (1000 * speed_kmh)
```

- First line: what it does, in one sentence. Then only what the name and the types do not say: units, columns of a table, files written, a method's reference.
- For tables: the required columns and the ones returned.
- Comments give the reason for something unexpected. No dates, authors, history, or repetition of the code.

### Files

| Kind | Where |
|---|---|
| code, docs, small settings, small test data | tracked |
| downloads | the cache, never the repository |
| results, maps, figures, logs | untracked output folders |
| keys, passwords, server names, local paths | never, not even in a notebook output |
| private notes | `*.local.md`, ignored by git |

UTF-8, LF line ends, lower-case names without spaces. Over 10 MB a commit is refused once, over 49 MB always.

### Documentation

| Page | Content |
|---|---|
| `README.md` | the studies, install, layout |
| `<study>/README.md` | purpose, commands in order, table of `additional_data/` |
| `docs/` | the site (Material for MkDocs); reports of the fits in `docs/reports/`; a new page goes in `nav` of `mkdocs.yml` |

Methods and formulas belong in the docs of the package that computes them: link to them.

- Plain words, short sentences, tables, one idea per line. What it does now, not how it came to be. No praise, no repetition.
- A change of behaviour, argument or column changes its docs in the same pull request.
- Every link, path and command in the docs has been tried. `mkdocs build --strict` passes without warnings.

### Tests

- One `tests/test_<module>.py` per module, on small synthetic data whose right answer you can work out by hand.
- No network and no untracked file. A test that needs the network is marked and skipped by default.
- A bug fix comes with the test that failed before it. Test the edges: empty table, one row, nulls, border of the area.
- Slow tests are split so that they can run in parallel. A skipped test says why.

### Git

- Branch from `main`, one subject per pull request, a title that says what changes for the user.
- Do not mix a refactor with a change of results.

<!-- end of the shared standards -->

## Set up and test

```bash
uv sync --all-packages
export PYTHONPATH=tools:.
(cd tools && python -m pytest)
(cd city_science_network && python -m pytest)
python checks/check_page.py city_science_network andorra/map.html out.png
mkdocs build --strict
python3 tools/check_large_files.py --install
```

## Before a pull request to `main`

- [ ] Tests and the strict docs build pass.
- [ ] A refactor gives the same outputs as before (files compared).
- [ ] New sources checked against a known total.
- [ ] Pages opened on desktop and phone width.
- [ ] `git status` shows only code, docs, small settings and the final fit.
- [ ] README and `docs/` name the new files.
