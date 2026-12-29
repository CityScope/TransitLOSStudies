# City Science Network

Eleven city maps: Andorra, Beer Sheva, Boston, Concepción, Gipuzkoa, Guadalajara, Hamburg, San Francisco, Shanghai, Taipei and Toronto.

```bash
python run_all.py                       # every city, then the combined map
python run_all.py boston hamburg        # some cities
python run_city.py boston --census-only # one city, some steps
```

| Folder or file | What |
|---|---|
| `code/city_config.py` | the settings of every city |
| `code/` | feeds, observed transit use, combined map |
| `scoring/` | score, fit, scenarios and pages ([scoring/README.md](scoring/README.md)) |
| `areas.py` | the areas of each city |
| `<city>/` | output, not tracked |

## `additional_data/` (required, not in the repository)

Made by hand or obtained by a person. No script can download it, and without it the study does not run.

| Folder | What |
|---|---|
| `<city>/*.gpkg` | study area, urban core, municipality |
| `gtfs/<city>/` | reconstructed feeds (Andorra, Concepción, Guadalajara, Shanghai) and feeds no longer online |
| `assumed_feeds.json` | how the reconstructed routes are recognised |
| `feed_builders/` | programs that wrote the reconstructed feeds |
| `cache/` | census files behind a browser check (Statistics Canada) |

Add a city: [docs/NEW_COUNTRY_OR_CITIES.md](https://github.com/CityScope/TransitLOSStudies/blob/main/docs/NEW_COUNTRY_OR_CITIES.md).
