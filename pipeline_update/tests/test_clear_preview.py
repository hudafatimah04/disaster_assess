from unittest.mock import patch

import latest_imagery_worker as preview


def test_skips_obscured_scene_and_reuses_clear_crop(tmp_path):
    scenes = [
        {"id": day, "acquisition_datetime_utc": day, "scl_asset": {"href": day}}
        for day in ["2025-08-21", "2025-08-22"]
    ]
    with patch.object(preview, "__file__", str(tmp_path / "worker.py")), \
            patch.object(preview, "search_sentinel2_scenes", return_value=scenes), \
            patch.object(preview, "usable_percent", side_effect=[31.5383, 90]) as inspect, \
            patch.object(preview, "earth_crop", return_value={"scene": {
                "id": "2025-08-21", "valid_percent": 90, "preview_png": "test"}}) as crop:
        for _ in range(2):
            response = preview.earth_search_preview([76, 33, 76.01, 33.01], "2025-08-20", "2025-08-23")
            assert response["scene"]["id"] == "2025-08-21"
        assert inspect.call_count == 2
        crop.assert_called_once()
        assert crop.call_args.args[0] == scenes[0]


def test_unverified_crop_is_not_displayed():
    assert preview.cdse_crop({"assets": {}}, "2025-08-20", [76, 33, 76.01, 33.01]) == {"skipped": True}
