# TransitLOSStudies

Transit level-of-service maps, built with `geohierarchy`, `pyCensus`, `fancymaps`, `pyGTFSHandler`, `UrbanAccessAnalyzer` and `transitLOS`.

| Study | Area | Run | Writes |
|---|---|---|---|
| `city_science_network/` | 11 cities | `python run_all.py [city ...]` | `<city>/map.html` |
| `spain/` | Spain | `python run_provinces.py`, `python build_spain_map.py` | `map_out/` |
| `us_counties/` | United States | `python run_counties.py STATE`, `python merge_state.py` | `states/` |

Each study has its own README. Docs: https://cityscope.github.io/TransitLOSStudies/. For any other area use
[the notebook in Google Colab](https://colab.research.google.com/github/CityScope/transitLOS/blob/main/examples/transit_level_of_service.ipynb).

## Install

```bash
uv sync --all-packages
export PYTHONPATH=tools:.
```

API keys: `~/.config/ptlos/api_keys.json`. The fits need PyTorch: set `TORCH_PYTHON`.

## Layout

| Folder | What |
|---|---|
| `tools/studytools/` | code two or more studies use; no study imports another |
| `tools/` | large-file check, page server |
| `checks/` | checks of a finished map (Playwright) |
| `cache/` | shared downloads (or `STUDY_CACHE_DIR`), not tracked |
| `<study>/additional_data/` | **required**: hand-made data and files only a person can obtain, not tracked |

`additional_data/` is not published. Its files cannot be downloaded: without them the studies stop at the start and cannot be reproduced. Each study's README lists them.

New study or change: [CONTRIBUTING.md](https://github.com/CityScope/TransitLOSStudies/blob/main/CONTRIBUTING.md).

## Rules

- Tracked: code, docs, small settings and fit results. Never data, feeds, maps, keys or notes about a machine (`*.local.md`).
- Files over 10 MB are refused once and over 49 MB always: `python3 tools/check_large_files.py --install`.
- Tests: `python -m pytest` in `tools/` and in `city_science_network/`.

Licence: [EUPL-1.2](LICENSE)
