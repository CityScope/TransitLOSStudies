"""Updates the shares of the cities with a survey of all trips and one of the way to work.

    python3 fit/survey_pairs.py

Rewrites the shares of ``additional_data/fit/survey_pairs.csv`` and ``units_all_trips.csv`` (read by ``unit_rules.py``); cities and sources are taken from those files.
Shares are transit / (transit + motorized); commuting also leaves out "company transport or other". Districts and zones are summed by residents.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pycensus.transport.mobility.regions.spain import all_trips, ecepov, ine_urban, transit_share

INPUTS = Path(__file__).resolve().parents[1] / "additional_data" / "fit"


def over_motorized(transit: float, active: float) -> float:
    """Transit / (transit + motorized) from the shares of all trips."""
    return transit / (1 - active)


def commuting() -> dict:
    """``{city: share}`` of the way to work, of the INE's urban indicators or, for the cities they lack, its survey of 2021; by part of the name (``bilbao``)."""
    out: dict = {}
    for table in (ecepov.municipalities(), ine_urban.municipalities(2021)):
        out |= {k: v["transit_share"] / (v["transit_share"] + v["car_share"]) for n, v in table.items() if v.get("transit_share") is not None and v.get("car_share") for k in {transit_share.norm(n), *transit_share.norm(n).split("|")}}
    return out


def cities() -> gpd.GeoDataFrame:
    """The municipalities, with their name as ``key``."""
    return transit_share._municipal_polygons(None)


def main() -> None:
    """Recomputes and writes the shares."""
    pairs, own = pd.read_csv(INPUTS / "survey_pairs.csv"), pd.read_csv(INPUTS / "units_all_trips.csv", dtype={"place": str})
    work, muni = commuting(), cities()
    whole = {transit_share.norm(n): over_motorized(r["share_transit"], r["share_active"]) for n, r in all_trips.municipalities().iterrows()}
    zones = {x.name: x.polygons.to_crs(4326) for x in transit_share.layers(measure="transit_motorized", label_resolution=False)}
    every = {x.name: (x.polygons.to_crs(4326), x.column) for x in transit_share.layers(measure="transit", label_resolution=False)}

    pairs = pairs[pairs["source"].isin(["tarragona", *zones])].reset_index(drop=True) if "all_trips" in zones else pairs      # a survey without walking says nothing here

    def of_zones(source: str, city: str) -> float:
        """Share of the city over the source's zones inside it."""
        g, c = every["emq_camp_tarragona" if source == "tarragona" else source]
        m = zones["emq_camp_tarragona" if source == "tarragona" else source]
        area = muni[muni["key"] == city].to_crs(4326).union_all()
        inside = g[g.representative_point().within(area)]
        near = gpd.sjoin(gpd.GeoDataFrame(inside[[c]], geometry=inside.representative_point(), crs=4326), m[["share_transit_motorized", "geometry"]], predicate="within").dropna()
        t, tm = near[c].to_numpy(float), near["share_transit_motorized"].to_numpy(float)
        k = (t > 0) & (tm > 0)
        return float(t[k].sum() / (t[k] / tm[k]).sum())

    pairs["share_all_trips"] = [whole[c] if s == "all_trips" else of_zones(s, c) for s, c in zip(pairs["source"], pairs["city"])]
    pairs["share_commute"] = [next(work[p] for p in (c, *c.split("|")) if p in work) for c in pairs["city"]]
    own["share_all_trips"] = [whole[c] for c in own["city"]]
    assert np.isfinite(pairs[["share_all_trips", "share_commute"]].to_numpy()).all()
    pairs.to_csv(INPUTS / "survey_pairs.csv", index=False)
    own.to_csv(INPUTS / "units_all_trips.csv", index=False)


if __name__ == "__main__":
    main()
