"""Live assessment acquisition tests. No network or inference."""
from datetime import datetime, timezone, timedelta
from unittest.mock import patch
import sys
from pathlib import Path
import pytest
from shapely.geometry import box, mapping
from src.acquisition.event_time import eligible
from src.application.disaster_request import DisasterRequest
from src.acquisition.manager import AcquisitionManager
from src.acquisition.providers import sentinel1_gee
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))
import admin


def test_live_request_and_saved_event(tmp_path):
    data = dict(sensor_mode="live", event_time_utc="2025-09-02T02:00:00+05:45",
                bounds=[85.31,27.70,85.32,27.71], type="flood")
    with (patch.object(admin, "RUNS", tmp_path), patch.object(admin, "SAVED", tmp_path / "empty"),
          patch.object(admin, "ACTIVE", set()), patch.object(admin.threading, "Thread")):
        run = admin.start(data)
        folder = tmp_path / run["id"]
        request = admin.read(folder / "request.json")
        assert request["sensor_mode"] == "auto_best_available"
        assert request["event_time_utc"] == "2025-09-01T20:15:00+00:00"
        assert request["post_date_range"][0] == "2025-09-01"
        assert request["pre_date_range"][1] == "2025-08-31"
        admin.save(folder / "status.json", {"state":"complete"})
        admin.save(folder / "map.geojson", {})
        assert admin.start(dict(data,saved_only=True))["id"] == run["id"]
        with pytest.raises(ValueError):
            admin.start(dict(data,saved_only=True,event_time_utc="2025-09-02T02:01:00+05:45"))
        for bad in (None, "2025-09-01", "2025-09-01T01:00", "2099-01-01T00:00Z"):
            with pytest.raises(ValueError):
                admin.start(dict(data,event_time_utc=bad))


def test_strict_cutoff_and_gee_geometry(tmp_path):
    r = DisasterRequest(location="test",aoi=[1,1,1.01,1.01],pre_date_range=("2025-01-01","2025-01-31"),
                        post_date_range=("2025-02-01","2025-02-02"),event_time_utc="2025-02-01T08:00Z",
                        output_dir=tmp_path)
    m = AcquisitionManager(r, db_path=tmp_path/"test.db")
    def scene(t):
        return dict(acquisition_date="2025-02-01",acquisition_datetime_utc=t)
    for role in ("s1_post","s2_post"):
        for t in (None,"2025-02-01","2025-02-01T09:00","2025-02-01T08:00Z","2025-02-01T13:44+05:45"):
            assert not eligible(r,role,scene(t))
        assert eligible(r,role,scene("2025-02-01T08:00:01Z"))
        future = datetime.now(timezone.utc)+timedelta(days=1)
        assert not eligible(r,role,dict(acquisition_date=future.date().isoformat(),acquisition_datetime_utc=future.isoformat()))
    with patch.object(sentinel1_gee,"_build_ee_collection") as collection:
        collection.return_value.getInfo.return_value = {"features":[{"properties":{
            "system:index":"test","date":"2025-02-01","scene_footprint":mapping(box(0,0,2,2))}}]}
        assert m._scene_covers_request(sentinel1_gee.get_s1_collection(*r.post_window)[0])
    assert not m._scene_covers_request({"geometry":mapping(box(0,0,.2,.2))})
