"""Exercise the Studio API through live-selection code without contacting providers."""
from datetime import date, timedelta
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds

from src.acquisition.nrt_monitor import _extract_post_scene_provenance
from src.application.cli import load_disaster_request
from src.application.disaster_pipeline import DisasterPipeline
from src.constants import S2_BANDS

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))
import admin


def test_recent_geographic_request(tmp_path):
    bounds = list(transform_bounds(32631, 4326, 500100, 1000100, 500700, 1000700))
    today = date.today()
    payload = dict(bounds=bounds, before=["2020-01-01", "2020-02-01"])
    with (patch.object(admin, "RUNS", tmp_path), patch.object(admin, "SAVED", tmp_path / "empty"),
          patch.object(admin, "ACTIVE", set()), patch.object(admin.threading, "Thread")):
        recent = admin.start(dict(payload, sensor_mode="optical_pair"))
        request = load_disaster_request(tmp_path / recent["id"] / "request.json")
        admin.ACTIVE.clear()
        paired = admin.start(dict(payload, after=["2020-03-01", "2020-04-01"]))
        standard = load_disaster_request(tmp_path / paired["id"] / "request.json")
        assert set(standard.required_inputs) == {"s1_pre", "s1_post", "s2_pre", "s2_post"}
        assert not standard.allow_unvalidated_sar_placeholder
    assert request.required_inputs == ("s2_pre", "s2_post")
    profile = dict(driver="GTiff", height=80, width=80, crs="EPSG:32631",
                   transform=from_origin(500000, 1000800, 10, 10))
    for value in (4, 9):
        with rasterio.open(tmp_path / f"{value}.tif", "w", **profile, count=1, dtype="uint8") as dst:
            dst.write(np.full((80, 80), value, dtype="uint8"), 1)

    def search(**kwargs):
        day = date.fromisoformat(kwargs["end_date"])
        return [dict(id=f"scene-{day}-{value}", acquisition_date=(day - timedelta(days=i)).isoformat(),
                     scl_asset={"href": str(tmp_path / f"{value}.tif")}, aoi_coverage_percent=100)
                for i, value in enumerate((9, 4))]

    def download(**kwargs):
        scene = kwargs["scene"]
        path = tmp_path / (scene["id"] + ".tif")
        with rasterio.open(path, "w", **profile, count=len(S2_BANDS), dtype="float32") as dst:
            dst.write(np.random.default_rng(1).uniform(100, 3000, (len(S2_BANDS), 80, 80)).astype("float32"))
            dst.descriptions = tuple(S2_BANDS)
            dst.update_tags(scene_id=scene["id"], acquisition_date=scene["acquisition_date"],
                            source="earth-search", scl_asset_href=scene["scl_asset"]["href"])
        return str(path)

    with (patch("src.acquisition.manager.search_sentinel2_scenes", side_effect=search),
          patch("src.acquisition.manager.download_sentinel2", side_effect=download),
          patch("src.acquisition.manager.get_s1_collection") as sar):
        result = DisasterPipeline(request).run(stages=("discovery", "acquisition", "preprocessing"))
        sar.assert_not_called()
    assert result["stages"]["preprocessing"]["status"] == "completed", result["stages"]
    assert _extract_post_scene_provenance(result)["scene_id"] == f"scene-{today}-4"
    inputs = admin.read(Path(result["acquisition_manifest"]))["inputs"]
    assert inputs["s2_post"]["acquisition_date"] == (today - timedelta(days=1)).isoformat()
    assert inputs["s2_post"]["source"] == "earth-search"
