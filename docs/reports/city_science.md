# The score in the city science cities

One set of curves (waiting, walk, speed, mode) is fitted to the neighbourhoods of the cities, each city counting the same (`scoring/cities_fit.py`, library `transitlos.fit.cities`). Spain has its own fit; nothing passes from one to the other.

* **Transit share** is transit / (transit + motorized). Walking and cycling are left out and shown on their own.
* **Level of service.** The same service (headway, walk, speed, mode) has the same level of service in all 11 cities. One scale for all of them: their mean level of service is their mean transit share / 0.9 (each city counts the same), so 100 stands for a transit share of 90 %.
* **From level of service to share.** Each city has its own straight line: its slope, and where the data show one, a share that does not depend on the service.
* **Density and census** (density within 4 km; every indicator of income, wage, poverty, schooling and unemployment that the city's census has) move the share of a neighbourhood and leave the city's mean and line as they are. The strengths are shared, with own ones for Latin America. Car ownership is not used: it follows from the transit share.

**How the curves are fitted** (transitLOS, `docs/guide/fitting.md`). Every candidate curve is tried and weighted by how well it explains the shares; the curve is the weighted average and the band covers 90 % of the weight. Order:

1. *Waiting, walk and speed*, all modes equal, so speed takes all it can.
2. *Mode*, on what speed leaves.
3. *Density and census*, on what the finished level of service leaves.

| | fit | band (90 %) |
|---|---|---|
| Waiting at 5 / 15 / 30 / 60 min | .74 / .40 / .27 / .18 | .67-.83 / .28-.51 / .15-.38 / .08-.28 |
| Walk of 300 / 500 / 1,000 / 2,000 m | .92 / .70 / .36 / .10 | .73-1 / .52-.90 / .22-.52 / 0-.20 |
| Speed exponent | .53 | .28-.80 |
| Most a stop is worth (waiting x speed x mode) | 1 | set, not fitted |
| Bus against rail | .82 | .18-1 |

*Invented curves* (`scoring/results/invented.txt`, 24 sets on the same services) are found again with a bias of at most .06 and errors of .05-.10 (waiting and walk). The band of the evidence alone holds the true curve in only 46-83 % of the cases, so the bands above are widened by these errors. The speed exponent alone is not identified: it also takes part of the mode (bias .28; speed and mode together .06), and its band is not widened. The weight of the surroundings is uncertain (error .31). A needed base is found in 79 % of the cases, one that is not there is imagined in 12 %.

*Surroundings.* The mean service within 3 km counts too, with weight .57 (84 % of the evidence for this distance).

*Base share.* A base is used only where the shares ask for one with the curves found in the other cities. Probability: Concepción 100 %, Guadalajara 94 %, Toronto 39 %, Boston 22 %, Beersheba 22 %, San Francisco 9 %. Only the first two have one.

*Other forms tried* (R² left out, service alone): no limit on a stop .28, limit 1 .30, lower limits up to .35 but then every centre has the same level. Two distances of surroundings at once are no better than one. Density within 4 km alone is better than two distances (.29 against .23).

R² on neighbourhoods left out of the fit:

| City | density + census, no service | literature | literature + density + census | fit | fit + density | fit + density + census |
|---|---:|---:|---:|---:|---:|---:|
| Boston | 0.68 | 0.64 | 0.68 | 0.72 | 0.74 | 0.75 |
| San Francisco | 0.67 | 0.33 | 0.54 | 0.51 | 0.57 | 0.60 |
| Concepción | 0.67 | 0.22 | 0.74 | 0.12 | 0.10 | 0.69 |
| Toronto | 0.29 | 0.36 | 0.41 | 0.30 | 0.39 | 0.53 |
| Beersheba | 0.37 | -0.05 | 0.14 | 0.21 | 0.23 | 0.39 |
| Guadalajara | 0.19 | -0.07 | 0.21 | -0.16 | -0.27 | 0.22 |
| **Mean** | 0.48 | 0.24 | 0.45 | 0.28 | 0.29 | 0.53 |

Taipei has too few areas to judge (7), and Hamburg, Gipuzkoa and Andorra too few or too large ones; Shanghai publishes only a mean share and takes the slope of Taipei. In Guadalajara the share follows the wealth of the area much more than the service.

The steps and files are in `city_science_network/scoring/README.md`; Spain is in `spain/fit/README.md`.
