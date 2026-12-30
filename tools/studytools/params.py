"""Parameters shared by every city (`StudyParams`); one region for all, so every level of service is on the same scale."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from typing import Optional


@dataclass(frozen=True)
class StudyParams:
    """Parameters of `studytools.pipeline.run_city_study`.

    Attributes:
        region: `transitlos.scoring.defaults.REGIONS` key, the same for every city.
        walk_distance_steps: Isochrone distance steps (m).
        h3_resolution: Resolution of the population grid (res 11, about 46 m across, close to a census block).
        h3_street_max_dist_m: A cell exists if its centre is within this distance (m) of a street.
        h3_occupancy_min_per_km2: Residents plus workplaces per km2 to keep a finest cell.
        map_h3_resolutions: Resolutions drawn as zoom bands, one archive each.
        census_levels: US census levels joined to the grid; ACS is not published for blocks.
        score_bins: Score buckets of `compute_level_of_service` (30: max error 0.017).
        stats_h3_resolution: Resolution of the statistics (finest cells are too noisy).
        analysis_start_time: Start of the service window.
        analysis_end_time: End of the service window.
        analysis_day_type: "weekday", "saturday" or "sunday".
        score_bin_width: Step `level_of_service` is rounded to.
        street_simplify_distance: Node cluster distance (m) of the street network.
        isochrone_chunk_h3_resolution: H3 resolution of the chunks for isochrones, census join and resampling; None = whole area.
        isochrone_chunk_buffer_m: Buffer (m) of each isochrone chunk; must be >= max(walk_distance_steps) when chunking.
        census_chunk_buffer_m: Buffer (m) of census-join and resampling chunks; polygons larger than it are apportioned approximately.
        tile_chunk_buffer_m: Buffer (m) of chunked tile generation.
        chunked_h3_output: H3 resolution of the tiles of a chunked grid output (`h3_grid_chunks/`); None = one `h3_grid.parquet`.
    """

    region: str = "global"
    walk_distance_steps: tuple[float, ...] = (400.0, 800.0, 1200.0, 2000.0)
    h3_resolution: int = 11
    h3_street_max_dist_m: float = 125.0
    h3_occupancy_min_per_km2: float = 10.0
    map_h3_resolutions: tuple[int, ...] = (5, 7, 8, 9, 10, 11)
    census_levels: tuple[str, ...] = ("blockgroup", "tract", "place", "county")
    score_bins: int = 30
    stats_h3_resolution: int = 9
    analysis_start_time: time = time(6, 0)
    analysis_end_time: time = time(22, 0)
    analysis_day_type: str = "weekday"   # the analysis day: "weekday" (working day), "saturday" or "sunday"
    score_bin_width: float = 0.05
    street_simplify_distance: float = 30.0
    isochrone_chunk_h3_resolution: Optional[int] = None
    isochrone_chunk_buffer_m: float = 1000.0
    census_chunk_buffer_m: float = 200.0
    tile_chunk_buffer_m: float = 100.0
    chunked_h3_output: Optional[int] = None


GLOBAL_PARAMS = StudyParams()


def apply_memory_dial(params: StudyParams) -> StudyParams:
    """`params` with the chunk size taken from the environment (`STUDY_CHUNK_H3_RES`, `STUDY_CHUNK_BUFFER_M`) when set; used by run_all.py's memory retries."""
    import dataclasses
    import os

    res = os.environ.get("STUDY_CHUNK_H3_RES")
    if not res:
        return params
    return dataclasses.replace(params, isochrone_chunk_h3_resolution=int(res),
                               isochrone_chunk_buffer_m=float(os.environ.get("STUDY_CHUNK_BUFFER_M", params.isochrone_chunk_buffer_m)))
