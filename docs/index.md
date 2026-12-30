---
title: TransitLOSStudies
headline: "Transit level of service maps"
lead: "Cities of the City Science Network, Spain and US counties."
start: studies/
examples: https://cityscope.github.io/transitLOS/examples/transit_level_of_service_map/
map: https://cityscope.github.io/transitLOS/examples/transit_level_of_service_result.html
art: "Level of service in the 11 cities of the City Science Network"
api: https://cityscope.github.io/transitLOS/api/
---

| Study | Coverage |
|---|---|
| **City Science Network** | 11 metropolitan areas |
| **USA** | every county |
| **Spain** | every province |

The interactive maps of these studies are built by the code in this repository (`city_science_network`, `us_counties`, `spain`) and can be published on any static web host.

## Your own area

The same study for any area, from public data:
[open the notebook in Google Colab](https://colab.research.google.com/github/CityScope/transitLOS/blob/main/examples/transit_level_of_service.ipynb).

## The studies

How the maps are built and how to run them again: [the studies](studies.md).

The packages behind them, each with its own documentation:
[geohierarchy](https://cityscope.github.io/geohierarchy/),
[pygeofeatures](https://cityscope.github.io/pyGeoFeatures/),
[pyCensus](https://cityscope.github.io/pyCensus/),
[pyGTFSHandler](https://cityscope.github.io/pyGTFSHandler/),
[UrbanAccessAnalyzer](https://cityscope.github.io/UrbanAccessAnalyzer/),
[transitLOS](https://cityscope.github.io/transitLOS/).
