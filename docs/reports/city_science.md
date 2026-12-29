# The score in the city science cities

One set of curves (waiting, walk, speed, mode) is fitted to the neighbourhoods of the cities, each city counting the same (`scoring/cities_fit.py`, library `transitlos.fit.cities`). Spain has its own fit; nothing passes from one to the other.

* **Transit share** is transit / (transit + motorized). Walking and cycling are left out and shown on their own.
* **Level of service.** The same service (headway, walk, speed, mode) has the same level of service in all 11 cities. One scale for all of them: their mean level of service is their mean transit share / 0.9 (each city counts the same), so 100 stands for a transit share of 90 %.
* **From level of service to share.** Each city has its own straight line: its slope, and where the data show one, a share that does not depend on the service.
* **Density and census** (density within 1 and 7 km; every indicator of income, wage, poverty, schooling and unemployment that the city's census has) move the share of a neighbourhood and leave the city's mean and line as they are. The strengths are shared, with own ones for Latin America. Car ownership is not used: it follows from the transit share.

**How the curves are fitted** (transitLOS, `docs/guide/fitting.md`). Every candidate curve is tried and weighted by how well it explains the shares; the curve is the weighted average and the band covers 90 % of the weight. Order:

1. *Waiting, walk and speed*, all modes equal, so speed takes all it can.
2. *Mode*, on what speed leaves.
3. *Density and census*, on what the finished level of service leaves.

| | fit | band (90 %) |
|---|---|---|
| Waiting at 5 / 15 / 30 / 60 min | .77 / .44 / .31 / .22 | .69-.87 / .31-.57 / .20-.44 / .12-.33 |
| Walk of 300 / 500 / 1,000 / 2,000 m | .85 / .64 / .32 / .09 | .63-1 / .47-.78 / .19-.47 / .03-.19 |
| Speed exponent | .46 | .25-.72 |
| Bus against rail | .82 | .18-1 |

*Invented curves* (`scoring/results/invented.txt`, 24 sets on the same services) are found again with a bias of at most .06 and errors of .04-.10; the bands include them. A needed base is found in 78 % of the cases, one that is not there is imagined in 15 %.

*Surroundings.* The mean service within 2 km counts too, with weight .50 (86 % of the evidence for this distance).

*Base share.* A base is used only where the shares ask for one with the curves found in the other cities. Probability: Concepción 100 %, Guadalajara 95 %, Toronto 48 %, Beersheba 20 %, Boston 18 %, San Francisco 6 %. Only the first two have one.

R² on neighbourhoods left out of the fit:

| City | density + census, no service | literature | literature + density + census | fit | fit + density | fit + density + census |
|---|---:|---:|---:|---:|---:|---:|
| Boston | 0.70 | 0.64 | 0.67 | 0.72 | 0.71 | 0.74 |
| San Francisco | 0.67 | 0.33 | 0.51 | 0.48 | 0.55 | 0.57 |
| Concepción | 0.69 | 0.22 | 0.75 | 0.14 | 0.19 | 0.70 |
| Toronto | 0.25 | 0.34 | 0.33 | 0.27 | 0.26 | 0.42 |
| Beersheba | 0.42 | -0.05 | 0.12 | 0.14 | 0.15 | 0.39 |
| Guadalajara | 0.12 | -0.07 | 0.02 | -0.16 | -0.51 | 0.05 |

Taipei has too few areas to judge (7), and Hamburg, Gipuzkoa and Andorra too few or too large ones; Shanghai publishes only a mean share and takes the slope of Taipei. In Guadalajara the share follows the wealth of the area much more than the service.

The steps and files are in `city_science_network/scoring/README.md`; Spain is in `spain/fit/README.md`.
