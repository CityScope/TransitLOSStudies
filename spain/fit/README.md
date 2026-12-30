# Spain score fit

The fit of the score on the observed transit use of Spain, pooled over the provinces that have sub-municipal survey units. It shares its method with the city science fit, but no data and no result.

Order (after `run_provinces.py all` has finished the pipeline, the national station table, the parts and the merge):

1. `python fit/outcomes.py [province ...]` writes `provinces/<code>/results/outcomes.parquet` from the sub-municipal sources of `pycensus ... spain.transit_share.layers(measure="transit_motorized")` (universe transit / (transit + motorized)).
2. Fit data, per province with units, with the study folder pointed at the provinces:

       export STUDY_ROOT=<this study>/provinces STUDY_RESULTS=results/metro STUDY_STATIONS=<this study>/data/scoring STUDY_RAIL_MAX=200
       python city_science_network/scoring/build_fit_data.py <code> ...

   Every unit is used, municipal ones included (`FIT_MIN_RES=0`); each unit keeps its pycensus resolution label, polygon type and survey date.

## The national fit (the map's scoring)

    python fit/national_data.py && python fit/unit_rules.py
    $TORCH_PYTHON fit/national_fit.py            # the curves, their bands and the relation -> results/national.json
    $TORCH_PYTHON fit/national_fit.py invented   # the check on invented curves -> results/invented.txt
    python fit/national_score.py preset; python fit/national_score.py cells; python fit/national_score.py stops
    python fit/apply_fit.py national        # then build_spain_map.py

Method: transitLOS, `docs/guide/fitting.md` (`transitlos.fit`). One relation holds for the whole country, with no parameter for any province or city and no base share. The service comes first; density and census only add to it.

| | fit | band (90 %) |
|---|---|---|
| Waiting at 5 / 15 / 30 / 60 min | .73 / .37 / .24 / .16 | .62-.84 / .26-.49 / .11-.37 / .03-.29 |
| Walk of 300 / 500 / 1,000 / 2,000 m | .98 / .34 / .06 / .01 | .77-1 / .12-.55 / 0-.24 / 0-.12 |
| Speed exponent | .31 | .17-.46 |
| Bus against rail | .70 | .54-.84 |

Invented curves on the same services (`results/invented.txt`, 24 sets) are found again a little too low (waiting .03-.05, walk up to .08) and with errors of .07-.13; the bands of waiting and walk include them. The speed exponent is found .19 too high with an error of .29: it is not well known.

The mean service around a place counts too, with weight 1.30, within about 8 km (74 % of the evidence is for 7.4 or 8.3 km). A stop is worth 1 at most (a train at 30 km/h without waiting).

R2 of areas left out of the fit:

| | literature | fit |
|---|---:|---:|
| Level of service | .473 | .683 |
| + density | .603 | .724 |
| + density and census | .614 | .730 |

Density without any service reaches .642, with the census .701: the service follows the size of the city, so they already tell most of it. A base share would be likely by the test (95 %, a share term of .31), but Spain is fitted without one: no service, no transit.

Other forms on the same data (`transitlos.fit.variants`), R2 of areas left out with the service alone unless said:

| Form | R2 |
|---|---:|
| Limit of a stop: none / 1 (used) / .65 / .4 / .25 | .673 / .671 / .687 / .679 / .705 |
| Service around: none / within 8 km (used) / .5 and 8 km | .622 / .673 / .678 |
| With density within 1 km (used) / 1 and 7 km / .5 and 3 km | .721 / .698 / .728 |

**Scale.** After every fit the level of service is scaled so that the mean of the country is its mean transit share / 0.9: the straight line then gives 9 points of share for 10 of level of service and reaches 90 % at 100. Spain's mean share is about 19 % of the trips by transit or motorized, so its mean level of service is about 21. The factor is `curves.scale` in `results/national.json`; it goes into the speed first (score 1 at 25 instead of 30 km/h at most) and only its remainder into the mode factors, and changes no share. Waiting and walk never pass 1 (`transitlos.country.share_model.split_scale`).

**Shares.** Transit / (transit + motorized): walking, cycling and "company transport or other" are left out. Surveys that only ask for the way to work are converted to all trips by the ratio of both in the surveys that ask for all (`unit_rules.py`): one national ratio, and by comarca around Barcelona from the EMEF, whose trips have purposes (`pycensus`, `emef.all_trips_ratio`).
