# Scoring fits: reports

1. [The score in the city science cities](city_science.md): the curves of the cities, their scale, and how well they predict transit use in neighbourhoods left out of the fit.
2. [Spain](https://github.com/CityScope/TransitLOSStudies/blob/main/spain/fit/README.md): a fit of its own.

| | Code | Data |
|---|---|---|
| Curves of the cities | `city_science_network/scoring/cities_fit.py`, library `transitlos.fit.cities` | `city_science_network/data/cities_fit/` |
| Scale and lines of the cities | `city_science_network/scoring/build_presets.py`, `share_models.py` | `city_science_network/scoring/results/` |
| Spain, with curves of its own | `spain/fit/national_fit.py`, library `transitlos.fit.national` | `spain/data/national_fit/`, `spain/fit/results/` |
