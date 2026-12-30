# City science study

Fits the transit score (waiting x speed x walk x mode) to the observed transit use of the cities, below the municipality, and builds their maps. The cities have curves of their own: nothing passes between them and Spain or the US.

The method (order, bands, tests of the surroundings and of a base, invented curves) is in transitLOS `docs/guide/fitting.md`.

## Transit use below the municipality, per city

`scoring/outcomes.py` writes `<city>/results/outcomes.parquet`: one row per unit of the finest published geography, with its transit
share, the commuters or trips behind it, and the surveyed sample where the source gives it.

| City | Source | Unit (count) | Measure |
|---|---|---|---|
| Boston | ACS 5-year | block group (3,510) | commuters by mode, residence |
| San Francisco | ACS 5-year | block group (4,332) | commuters by mode, residence |
| Toronto | Statistics Canada census 2021 | dissemination area (9,712) | commuters by main mode, residence |
| Concepcion | INE Censo 2024 | block (manzana) / rural entity (10,470) | commuters by mode, residence |
| Beersheba | CBS census 2022 public-use file per sub-quarter | sub-quarter / locality (30) | commuters by main mode, residence |
| Guadalajara | IMEPLAN Encuesta Origen-Destino 2023 | centralidad of residence (71; the 42 with enough surveyed commuters and a feed are fitted; the survey's AGEBs and microzones are too noisy to fit) | surveyed workers by main mode of the first work trip (24,152 surveyed) |
| Gipuzkoa | PMUS San Sebastian 2024-2029 neighbourhood sheets (EM CAPV 2021 + 2022 oversample); outside Donostia the Estudio de la Movilidad de la CAPV 2021 origin-destination matrices | neighbourhood of Donostia (15), comarca elsewhere | weekday trips by mode, all purposes, by origin |
| Taipei | Taipei DOT daily mode-use survey 2018; in New Taipei the MOTC survey 2010 (Taipei DOT report 102-03); Keelung and Taoyuan publish city totals only | district of Taipei City (12), traffic zone of New Taipei (7) | vehicles used on commuting / school trips |
| Hamburg | MiD 2023 (the city's modal-split WFS); outside the city the MiD 2017 Metropolregion report | Bezirk (7), Kreis (13) | residents' trips by main mode |
| Andorra | ENM 2050 citizen survey 2021 | parish (7) | respondents' modes the day before |
| Shanghai | -- | -- | nothing below the city is published |

Notes on the measures:

* Commuters by residence (Boston, San Francisco, Toronto, Concepcion, Beersheba, Guadalajara) are the outcome of the US fit. The
  trip-based units (Donostia by origin, Hamburg and Andorra by residence) and Taipei's vehicle counts measure something else: each
  city keeps its own level and is compared on its own, not pooled with the commuters.
* Guadalajara has about 16 to 23 surveyed commuters per AGEB (about 280 per centralidad): `outcomes.py` therefore takes the centralidad, the
  coarsest survey level with enough units; a unit weighs the people it stands for (`n_tc`, expanded) and the likelihood counts its surveyed sample (`n_sample_tc`). Units that no feed reaches are left out.
  Its AGEBs are the survey's own 2020 urban AGEBs, then INEGI's urban and rural AGEB layers.
* Finer data exist only on request: MobiHam 2022 microdata with the Stadtteil of residence (Hamburg, 104 Stadtteile), the MOTC survey
  microdata with the district (Taipei, later years than 2018), the EM CAPV microdata (Gipuzkoa, municipalities above 10,000
  inhabitants), the TTS 2022 by traffic zone (Toronto, trips next to the census commuters).

The fits and the maps use transit against the motorized modes only (`share_tc` = transit / (transit + car), car = every trip that is neither transit nor walking nor cycling), as the US fit. Walking is
shown on its own, as a share of all trips (`walk_share`; `active_share` where a source has walking and cycling together). `bake_city.py` puts both on the map tables (`transitlos.web.mode_columns`).

## Steps

1. `scoring/run_city.py`: station profiles, street-network search and the res-11 cell / station table of `transitlos.scoring` on each city's
   feeds and streets (20 service options per station, 15 stations per cell); `scoring/build_city_web.py`: the map.
   The map has an editor (the "Edit" button; `transitlos/web/frontend/score_edit.js` on `transitlos/web/frontend/edit.js`): routes and stations
   are changed in the browser and the score recomputed there. Every change is a factor on whole routes: speed (all travel times divided),
   headway (the headway at every station multiplied; the new timetable runs from the departure closest to the middle of the 6-22 h window at
   the new interval), mode, deletion; a station's table edits one route or all its routes (of one mode) together; new lines add stations (a
   point within 150 m of a station joins it; a new station reaches the cells within 1.5 km of street distance, estimated as the straight
   distance times the city's detour factor). The stations an edit touches get their profiles rebuilt from their departures exactly as
   `transitlos.transit.profiles` builds them; only the cells listing those stations are rescored. `run_city.py` saves the departures per
   station and route, `build_city_web.py` exports them (`transitlos.web.export.export_routes`).
2. `scoring/outcomes.py`: the outcome table per city (above).
3. `scoring/build_fit_data.py`: per city the outcome units, their populated res-11 cells (the cell centre in the unit; within 100 m for units
   drawn without the streets), the cells' service items and the units' controls (population-weighted over the cells) -> `<city>/scoring/fit/`.
4. The score: `scoring/build_cities_data.py` writes the cities' neighbourhoods, `scoring/cities_fit.py` (with `TORCH_PYTHON`) fits the curves -> `scoring/results/cities_fit.json`; with `invented` it checks itself on
   invented curves -> `scoring/results/invented.txt`. `scoring/build_presets.py` writes the map's presets.
   The census is every indicator of income, median wage, poverty, schooling, graduates, basic education and unemployment that a city's census has, none as a stand-in for another; Latin America (Concepcion,
   Guadalajara) has its own strengths for them. Car ownership is never used: it follows from the transit share.
   `build_presets.py` also sets the scale: the mean level of service of the 11 cities (each counts the same) is their mean transit share / 0.9, so 100 stands for a share of 90 %. It is one scale for all cities:
   a level of service is the same service (headway, walk, speed, mode) in each of them; the transit share it gives is the city's own line (step 5). Spain's map has its own scale.
5. A city's own relation from level of service to transit share: `scoring/share_models.py`. Nothing is searched: the straight line through no service and through the city's mean level of service and mean
   share (a city whose shares ask for one has a base, `tests.base` of step 4). The service around counts within the distance the fit found. The density within 1 and 7 km and the census move an area's own share, with
   strengths shared by all cities (`scoring/results/city_models.json`, from step 4); the city's mean and the steepness of its line stay as they are. A place without areas of its own uses the level of service alone.
   It writes `results/share_r2.json` (lines, and the R2 of every model on areas left out: the table of the Scoring tab) and `<city>/scoring/share_link.json` (the shift of every unit, and what the page needs for a
   Custom scoring).

## Scenarios (the pages' "Scoring" tab)

A scenario is a **recipe that ends as edits of the network** (a headway factor per route, removed stops, new lines: the editor's own record), so every kind can be shown on the
map, edited further, copied, compared and costed in the same way. The kinds only differ in how the edits are made (`transitlos/web/frontend/score_scenarios.js`, the logic is `transitlos/web/frontend/scenarios.js`):

| Kind | What it does |
|---|---|
| Frequency dial | one slider per mode, half the frequency up to three times it; every route of the mode gets the same factor; vehicles and cost are shown while sliding |
| Service goal | cells with people are cut into 4 groups of equal numbers by a column; each group gets a minimum score; the cheapest frequency increases reaching them are searched (never beyond x3 a route's frequency; 25 s limit, then the best so far) |
| Equality | frequency is raised until the median score of the people of a column equals the median of everyone (offered when the area has more than one count column) |
| My edits | whatever is drawn in the editor (Edit button) |

The scope of the scenarios is the routes with a stop in the map view when the panel opens (button "Add routes in view" adds more). Feed errors are tamed: a speed outside what the mode can do takes
the mode's usual one, and a route shape much longer than the chain of its stops is replaced by that chain.

*Compare* scores every scenario with the map's own scoring for the whole area or the map view: mean score, change, investment (purchase price of the extra vehicles by mode and country, `COSTS` in
`scenarios.js`) in total and per person, and vehicles by mode. Scenarios are kept in the browser (per map). In a map with a Ranking tab and census units, each scenario adds three columns
(score, change, investment per person) to the "Rank by" list through `window.__rkExtraCols` (`transitlos/map/ranking_tab.py`), so places can be ranked by what a scenario does to or costs them.

**Share goal** (every place with a line): each group of cells gets a target transit share; the place's line and the shift of the cell's unit (`scoring/share_models.py`) turn it into a minimum level of
service per cell (`shareAt`, `scoreForShare` in `scenarios.js`), then the cheapest frequency increases that reach it. A place with a published average only (Andorra, Shanghai) has the line through that average; Shanghai, whose data holds only part of its service, takes the slope of Taipei and the base that gives its own average.

**Share model of the scenarios**: a cell's share is `base + slope x level of service` (never over 100 %; `transitlos.scoring.share_link`), its odds moved by the shift of its unit. `run_scenarios.py` sets the slope so that the base scenario reproduces the published metro share; `build_city_web.py` ships the shifts as `cell_off.bin`. The same model draws the "Transit share (estimated)" and "Change in transit share" options of Color by.

**Land use**: `build_landuse.py` writes `<city>/results/landuse_cells.parquet` (`landuse`, a share per class and the unbuildable share per cell, from the OpenStreetMap extract), the same columns into the map's tables (run it before the map build) and the same for the cells of the potential borders (`landuse_markers.parquet`, H3 level 10; 9 for Shanghai). The map build reads it (environment `PTLOS_LANDUSE_CELLS`) to keep "more housing" out of unbuildable cells and to refit the Potential thresholds; `build_report.py` does the same for the report data.

**Ranking tab** (cities with census units in `results/outcomes.parquet`; `build_city_web.py` writes `cell_bg.bin` and the units' ids): units ranked by any scenario column. Boxes: *Scenario A*, *Compare with* (none, Base or another scenario), *Show* (score, change, investment per person, or all three); with a second scenario the difference B − A is added. *Rank by* and the order are selectable. The columns come from `window.__rkExtraCols`, the same hook the nation-wide ranking tab takes.

**3D view and buildings**: unchanged by the scenarios (checked on all 11 pages).

Not done: the US page has no route data (no editor), so scenarios work on the city pages only.
