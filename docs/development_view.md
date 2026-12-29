# The development view: more housing, more transit

Every map has a view that marks the places where the service and the density do not match. It is computed on the H3 resolution-9 cells: for each US county, each
Spanish province and each city on its own, with the same method (`transitlos.stats.potential`).

**Method.** Two smooth curves are fitted on the cells of the area (cells with a service and a density; the density is the people per km2 within 3, 4 or 5 km of the cell, whichever correlates best with the service, so a cell is compared with its neighbourhood): the level of service a cell typically has at its density,
and the density a cell typically has at its level of service. They are splines through the means of quantile bins, so they follow the data where a straight line
in log density does not (on Boston's res-8 cells (tested at that resolution) the curve explains 0.50 of the variance of the level of service, the line 0.27).

* **Transit potential**: the points of level of service a cell lacks for its density. More than one residual standard deviation, in a cell above 1,000 people per
  km², marks it **more transit**.
* **Housing potential**: how much denser the cell would be at the typical density of places with its level of service. More than one residual standard deviation
  marks it **more housing**.

A cell with no service has no housing potential. Counties and provinces with fewer than 24 cells with service get no marks. The stats panel's regression plot draws
the curve and its band when the density field is on the x-axis. The earlier straight-line rule is still available (`equity_flag(..., method="linear")`).
