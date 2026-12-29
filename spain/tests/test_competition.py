"""Which routes may have competitors in Spain."""
import geopandas as gpd
import pytest
from shapely.geometry import box

from competition import routes_with_competitors


@pytest.mark.parametrize(("kind", "lon", "minutes", "allowed"), [
    (3, -1.0, 300, False), (3, 1.0, 300, True), (200, 1.0, 300, True),    # buses: only those that leave
    (3, 0.01, 300, False),                                                 # 850 m beyond the border
    (2, -1.0, 90, True), (2, -1.0, 240, False), (101, -1.0, 240, True),   # trains: only high speed
    (2, 1.0, 400, False), (0, 1.0, 300, False), (4, 1.0, 300, False)])
def test_buses_that_leave_and_high_speed_trains(tmp_path, kind, lon, minutes, allowed):
    border = tmp_path / "border.parquet"
    gpd.GeoDataFrame(geometry=[box(-5, 39, -2, 41), box(-2, 39, 0, 41)], crs=4326).to_parquet(border)
    feed = tmp_path / "feed"
    feed.mkdir()
    end = f"{8 + minutes // 60:02d}:{minutes % 60:02d}:00"
    tables = {"stops": f"stop_id,stop_lat,stop_lon\na,40,-4\nb,40,{lon}\n", "routes": f"route_id,route_type\nr,{kind}\n", "trips": "route_id,service_id,trip_id\nr,s,t\n",
              "stop_times": f"trip_id,arrival_time,departure_time,stop_id,stop_sequence\nt,08:00:00,08:00:00,a,1\nt,{end},{end},b,2\n"}
    for name, text in tables.items():
        (feed / f"{name}.txt").write_text(text)
    assert routes_with_competitors(border, str(feed)) == ({"r"} if allowed else set())
