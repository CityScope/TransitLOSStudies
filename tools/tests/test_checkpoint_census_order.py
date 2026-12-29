"""The census levels of a map-inputs checkpoint come back coarse to fine (the zoom bands of the map follow that order), not in the alphabetical order of the files."""
import geopandas as gpd
from shapely.geometry import box

from studytools.pipeline.checkpoints import _map_inputs_checkpoint_dir, _read_map_inputs_checkpoint


def _level(n):
    """Census level of ``n`` squares."""
    return gpd.GeoDataFrame({"GEOID": [str(i) for i in range(n)]}, geometry=[box(i, 0, i + 1, 1) for i in range(n)], crs=4326)


def test_levels_are_coarse_to_fine(tmp_path):
    """Levels come back ordered by size, not by file name."""
    d = _map_inputs_checkpoint_dir(tmp_path)
    d.mkdir(parents=True)
    for name, n in (("block", 40), ("blockgroup", 12), ("county", 2), ("tract", 25)):   # alphabetical: block, blockgroup, county, tract
        _level(n).to_parquet(d / f"census_{name}.parquet")
    g = _level(3).assign(_stats_core=True)
    g.to_parquet(d / "h3_res8.parquet")
    (d / "stats_h3_resolution.txt").write_text("8")
    gpd.GeoDataFrame({"a": [1]}, geometry=[box(0, 0, 1, 1).boundary], crs=4326).to_parquet(d / "routes_lines.parquet")
    out = _read_map_inputs_checkpoint(tmp_path)
    assert list(out[1]) == ["county", "blockgroup", "tract", "block"]
