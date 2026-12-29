"""Operator, authority and level of every feed and route of the Spanish GTFS in cache/gtfs/spain_nap (rules in pyGTFSHandler).

    python code/gtfs_operators.py

Writes data/gtfs_feed_meta.csv (one row per feed) and data/gtfs_routes_agency.parquet (one row per route).
Optional additional_data/gtfs_feed_defaults.csv (feed_id, authority, authority_level): known default per feed.
"""
from pathlib import Path

import geopandas as gpd
import pandas as pd
from pyGTFSHandler.downloaders.spain.operators import describe_feeds

HERE = Path(__file__).resolve().parents[1]
NAP = HERE.parent / "cache" / "gtfs" / "spain_nap"


def main() -> None:
    """Describes the feeds and writes both tables."""
    m = pd.read_csv(NAP / "manifest.csv")
    m = m[m["status"].isin(["ok", "ok_expired"]) & ~m["modes"].fillna("").str.contains("Aéreo|Marítimo", regex=True)]
    munis = gpd.read_parquet(HERE.parent / "cache" / "spain" / "raw" / "gisco_lau" / "es_municipalities.parquet")
    defaults = pd.read_csv(HERE / "additional_data/gtfs_feed_defaults.csv", dtype=str).set_index("feed_id").to_dict("index") if (HERE / "additional_data/gtfs_feed_defaults.csv").exists() else {}
    items = [{"feed_id": r.feed_id, "path": NAP / r.file, "name": r.name, "publisher": r.organization, "defaults": defaults.get(str(r.feed_id))} for r in m.itertuples()]
    feeds, routes = describe_feeds(items, municipalities=munis)
    feeds.to_csv(HERE / "data/gtfs_feed_meta.csv", index=False)
    routes.to_parquet(HERE / "data/gtfs_routes_agency.parquet")
    print(routes["authority_level"].value_counts().to_string(), "\n", routes["route_level"].value_counts().to_string(), "\n", routes["basis"].value_counts().to_string())


if __name__ == "__main__":
    main()
