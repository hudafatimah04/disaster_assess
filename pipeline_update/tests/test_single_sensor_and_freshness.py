"""Tests for single-sensor modes, freshness-aware selection, UTC provenance, and model gating."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from shapely.geometry import box

from src.acquisition.manager import AcquisitionManager
from src.acquisition.providers.sentinel1_gee import get_s1_collection
from src.acquisition.providers.sentinel2_stac import download_sentinel2, search_sentinel2_scenes
from src.acquisition.scene_selector import SceneSelector
from src.application.cli import load_disaster_request, main
from src.application.disaster_pipeline import DisasterPipeline
from src.application.disaster_request import DisasterRequest
from src.inference.registry import check_model_for_inputs


def test_disaster_request_sensor_modes_and_backward_compatible_defaults():
    default_req = DisasterRequest(
        location="Default Event",
        pre_date_range=("2024-05-01", "2024-05-31"),
        post_date_range=("2024-07-01", "2024-07-31"),
        aoi=box(90.0, 26.0, 90.1, 26.1),
    )
    assert default_req.sensor_mode == "paired"
    assert default_req.selection_policy == "clearest_then_midpoint"
    assert default_req.force_full_predictions is True
    assert default_req.required_inputs == ("s1_pre", "s1_post", "s2_pre", "s2_post")

    optical_req = DisasterRequest(
        location="Optical Only",
        pre_date_range=("2024-05-01", "2024-05-31"),
        post_date_range=("2024-07-01", "2024-07-31"),
        aoi=box(90.0, 26.0, 90.1, 26.1),
        sensor_mode="optical_pair",
        selection_policy="latest_valid",
        event_time_utc="2024-07-10T06:00:00Z",
        max_post_age_hours=24.0,
        min_aoi_valid_percent=90.0,
    )
    assert optical_req.required_inputs == ("s2_pre", "s2_post")
    assert optical_req.event_time_utc == "2024-07-10T06:00:00Z"

    sar_req = DisasterRequest(
        location="SAR Only",
        pre_date_range=("2024-05-01", "2024-05-31"),
        post_date_range=("2024-07-01", "2024-07-31"),
        aoi=box(90.0, 26.0, 90.1, 26.1),
        sensor_mode="sar_pair",
    )
    assert sar_req.required_inputs == ("s1_pre", "s1_post")

    with pytest.raises(ValueError, match="cannot require Sentinel-1"):
        DisasterRequest(
            location="Mismatch",
            pre_date_range=("2024-05-01", "2024-05-31"),
            post_date_range=("2024-07-01", "2024-07-31"),
            aoi=box(90.0, 26.0, 90.1, 26.1),
            sensor_mode="optical_pair",
            required_inputs=("s1_pre", "s2_post"),
        )


def test_cli_accepts_new_sensor_and_freshness_fields(tmp_path, capsys):
    cfg = {
        "event_name": "Optical Dry Run",
        "pre_date_range": ["2024-05-01", "2024-05-31"],
        "post_date_range": ["2024-07-01", "2024-07-31"],
        "aoi": {"bbox": [90.0, 26.0, 90.1, 26.1]},
        "sensor_mode": "optical_pair",
        "selection_policy": "latest_valid",
        "event_time_utc": "2024-07-10T06:30:00Z",
        "max_post_age_hours": 12.0,
        "strict_freshness": True,
        "min_aoi_valid_percent": 95.0,
        "force_full_predictions": True,
        "output_dir": str(tmp_path / "out"),
    }
    cfg_path = tmp_path / "req.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    loaded = load_disaster_request(cfg_path)
    assert loaded.sensor_mode == "optical_pair"
    assert loaded.required_inputs == ("s2_pre", "s2_post")
    assert loaded.selection_policy == "latest_valid"
    assert loaded.max_post_age_hours == 12.0
    assert loaded.strict_freshness is True
    assert loaded.min_aoi_valid_percent == 95.0
    assert loaded.force_full_predictions is True

    exit_code = main(["--config", str(cfg_path), "--dry-run"])
    assert exit_code == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["status"] == "dry_run"
    assert preview["request"]["sensor_mode"] == "optical_pair"


def test_scene_selector_policies_midpoint_vs_latest_vs_clearest():
    candidates = [
        {
            "id": "mid_cloudy",
            "acquisition_date": "2024-07-15",
            "acquisition_datetime_utc": "2024-07-15T04:30:00Z",
            "coverage": 1.0,
            "quality_score": 72.0,
        },
        {
            "id": "newest_good",
            "acquisition_date": "2024-07-28",
            "acquisition_datetime_utc": "2024-07-28T04:45:00Z",
            "coverage": 1.0,
            "quality_score": 88.0,
        },
        {
            "id": "clearest_older",
            "acquisition_date": "2024-07-05",
            "acquisition_datetime_utc": "2024-07-05T04:30:00Z",
            "coverage": 1.0,
            "quality_score": 99.0,
        },
    ]
    selector = SceneSelector()

    by_mid = selector.select([dict(c) for c in candidates], reference_date="2024-07-15", policy="midpoint")
    assert by_mid[0]["id"] == "mid_cloudy"

    by_latest = selector.select([dict(c) for c in candidates], reference_date="2024-07-15", policy="latest_valid")
    assert by_latest[0]["id"] == "newest_good"

    by_clear = selector.select([dict(c) for c in candidates], reference_date="2024-07-15", policy="clearest_then_latest")
    assert by_clear[0]["id"] == "clearest_older"

    by_clear_and_date = selector.select(
        [
            *[dict(c) for c in candidates],
            {
                "id": "clearest_near_midpoint",
                "acquisition_date": "2024-07-14",
                "acquisition_datetime_utc": "2024-07-14T04:30:00Z",
                "coverage": 1.0,
                "quality_score": 99.0,
            },
        ],
        reference_date="2024-07-15",
        policy="clearest_then_midpoint",
    )
    assert by_clear_and_date[0]["id"] == "clearest_near_midpoint"


def test_s2_candidates_are_scored_by_native_scl_even_without_minimum_threshold():
    request = DisasterRequest(
        location="Clear-area ranking",
        pre_date_range=("2024-05-01", "2024-05-31"),
        post_date_range=("2024-07-01", "2024-07-31"),
        aoi=box(90.0, 26.0, 90.1, 26.1),
    )
    manager = AcquisitionManager(request=request, local_roots=[])
    scenes = [
        {"id": "cloudier-near-midpoint", "acquisition_date": "2024-07-15", "scl_asset": {"href": "scl-a"}},
        {"id": "clearer-near-midpoint", "acquisition_date": "2024-07-14", "scl_asset": {"href": "scl-b"}},
    ]
    with patch(
        "src.acquisition.manager.inspect_s2_aoi_scl_coverage",
        side_effect=[
            {"aoi_pixel_count": 100, "valid_pixel_count": 70, "aoi_valid_percent": 70.0, "class_counts": {}},
            {"aoi_pixel_count": 100, "valid_pixel_count": 95, "aoi_valid_percent": 95.0, "class_counts": {}},
        ],
    ):
        ranked = manager._rank_s2_candidates(
            scenes,
            reference="2024-07-15",
            selection_policy="clearest_then_midpoint",
        )

    assert [scene["id"] for scene in ranked] == ["clearer-near-midpoint", "cloudier-near-midpoint"]
    assert ranked[0]["selection_candidates"][0]["aoi_clear_fraction"] == 0.95
    assert ranked[1]["rank"] == 2


def test_providers_preserve_utc_timestamps_and_s2_download_searches_past_5_scenes():
    with patch("src.acquisition.providers.sentinel2_stac.requests.post") as mock_post:
        mock_post.return_value.json.return_value = {
            "features": [
                {
                    "type": "Feature",
                    "id": "S2A_LATE_SCENE",
                    "collection": "sentinel-2-l2a",
                    "bbox": [90.0, 26.0, 90.1, 26.1],
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[-180, -90], [180, -90], [180, 90], [-180, 90], [-180, -90]]],
                    },
                    "properties": {
                        "datetime": "2024-07-28T04:41:19.123000Z",
                        "created": "2024-07-28T11:15:00Z",
                        "eo:cloud_cover": 4.2,
                    },
                    "assets": {
                        "blue": {"href": "https://example.invalid/blue.tif"},
                        "scl": {"href": "https://example.invalid/scl.tif"},
                    },
                }
            ]
        }
        scenes = search_sentinel2_scenes(
            start_date="2024-07-01",
            end_date="2024-07-31",
            bands=["B2"],
            max_results=100,
            sort_direction="desc",
        )
        assert len(scenes) == 1
        assert scenes[0]["acquisition_datetime_utc"] == "2024-07-28T04:41:19.123000Z"
        assert scenes[0]["catalog_created_utc"] == "2024-07-28T11:15:00Z"
        assert mock_post.call_args.kwargs["json"]["sortby"] == [{"field": "properties.datetime", "direction": "desc"}]

    # Ensure download_sentinel2 uses limit=100 when scene_id is requested
    with (
        patch("src.acquisition.providers.sentinel2_stac.rasterio", object()),
        patch("src.acquisition.providers.sentinel2_stac.search_sentinel2_scenes", return_value=[]) as mock_search,
    ):
        with pytest.raises(FileNotFoundError):
            download_sentinel2(
                start_date="2024-07-01",
                end_date="2024-07-31",
                bands=["B2"],
                scene_id="S2A_TARGET_6TH_SCENE",
            )
        assert mock_search.call_args.kwargs["max_results"] == 100

    # Ensure GEE S1 metadata preserves acquisition_datetime_utc from system:time_start
    fake_collection = MagicMock()
    fake_collection.getInfo.return_value = {
        "features": [
            {
                "id": "COPERNICUS/S1_GRD/S1A_TEST",
                "geometry": None,
                "properties": {
                    "system:index": "S1A_TEST",
                    "date": "2024-07-16",
                    "system:time_start": 1721131532000,
                    "relativeOrbitNumber_start": 114,
                    "orbitProperties_pass": "ASCENDING",
                },
            }
        ]
    }
    with patch("src.acquisition.providers.sentinel1_gee._build_ee_collection", return_value=fake_collection):
        s1_records = get_s1_collection("2024-07-16", "2024-07-16")
        assert s1_records[0]["acquisition_datetime_utc"] == "2024-07-16T12:05:32Z"


def test_model_registry_and_auto_best_available_degradation(tmp_path):
    ok_paired, _, _ = check_model_for_inputs(None, {"s1_pre", "s1_post", "s2_pre", "s2_post"}, sensor_mode="paired")
    assert ok_paired is True

    ok_opt, reason_opt, spec_opt = check_model_for_inputs(None, {"s2_pre", "s2_post"}, sensor_mode="optical_pair")
    assert ok_opt is False
    assert spec_opt is not None and spec_opt.model_id == "xbd-s12-s2"
    assert "No validated single-sensor model" in reason_opt

    request = DisasterRequest(
        location="Auto degrade test",
        pre_date_range=("2024-07-01", "2024-07-05"),
        post_date_range=("2024-07-10", "2024-07-15"),
        aoi=box(0, 0, 1, 1),
        sensor_mode="auto_best_available",
        selection_policy="latest_valid",
        output_dir=tmp_path / "out",
    )
    manager = AcquisitionManager(request=request, local_roots=[], db_path=tmp_path / "catalog.db")
    decision = {
        "missing": ["s1_pre", "s1_post", "s2_pre", "s2_post"],
        "reused": [],
        "unsuitable": [],
        "replacement_required": [],
        "sensor_mode": "auto_best_available",
        "active_sensor_mode": "auto_best_available",
        "selection_policy": "latest_valid",
        "active_roles": ["s1_pre", "s1_post", "s2_pre", "s2_post"],
        "roles": {
            "s1_pre": {"status": "missing", "path": None, "candidate": None},
            "s1_post": {"status": "missing", "path": None, "candidate": None},
            "s2_pre": {"status": "missing", "path": None, "candidate": None},
            "s2_post": {"status": "missing", "path": None, "candidate": None},
        },
    }
    s2_pre_scene = {
        "id": "S2_PRE_LATEST",
        "acquisition_date": "2024-07-04",
        "acquisition_datetime_utc": "2024-07-04T05:00:00Z",
        "cloud_coverage": 5.0,
        "aoi_coverage_percent": 100.0,
        "scl_asset": {"href": "https://example.invalid/pre_scl.tif"},
    }
    s2_post_scene = {
        "id": "S2_POST_LATEST",
        "acquisition_date": "2024-07-15",
        "acquisition_datetime_utc": "2024-07-15T05:00:00Z",
        "cloud_coverage": 8.0,
        "aoi_coverage_percent": 100.0,
        "scl_asset": {"href": "https://example.invalid/post_scl.tif"},
    }
    with (
        patch("src.acquisition.manager.get_s1_collection", side_effect=RuntimeError("Earth Engine not initialized")),
        patch("src.acquisition.manager.search_sentinel2_scenes", side_effect=[[s2_pre_scene], [s2_post_scene]]),
        patch(
            "src.acquisition.manager.inspect_s2_aoi_scl_coverage",
            return_value={"aoi_pixel_count": 100, "valid_pixel_count": 100, "aoi_valid_percent": 100.0, "class_counts": {"4": 100}},
        ),
        patch("src.acquisition.manager.download_sentinel2", side_effect=[str(tmp_path / "s2_pre.tif"), str(tmp_path / "s2_post.tif")]),
        patch.object(
            manager,
            "_inspect_acquired",
            side_effect=[
                {"path": str(tmp_path / "s2_pre.tif"), "scene_ids": ["S2_PRE_LATEST"], "acquisition_date": "2024-07-04", "bands": ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"], "suitable": True, "scl_asset_href": "https://example.invalid/pre_scl.tif"},
                {"path": str(tmp_path / "s2_post.tif"), "scene_ids": ["S2_POST_LATEST"], "acquisition_date": "2024-07-15", "bands": ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"], "suitable": True, "scl_asset_href": "https://example.invalid/post_scl.tif"},
            ],
        ),
    ):
        updated = manager.fetch_remote_missing(decision)

    assert updated["active_sensor_mode"] == "optical_pair"
    assert updated["degraded_from"] == "paired"
    assert updated["active_roles"] == ["s2_pre", "s2_post"]
    assert updated["roles"]["s2_post"]["selection"]["freshness"]["image_age_hours"] is not None


def test_strict_freshness_blocks_stale_post_scene(tmp_path):
    request = DisasterRequest(
        location="Freshness Gate",
        pre_date_range=("2024-05-01", "2024-05-31"),
        post_date_range=("2024-07-01", "2024-07-31"),
        aoi=box(0, 0, 1, 1),
        sensor_mode="optical_pair",
        max_post_age_hours=1.0,
        strict_freshness=True,
        output_dir=tmp_path / "out",
    )
    manager = AcquisitionManager(request=request, local_roots=[], db_path=tmp_path / "catalog.db")
    decision = manager.decide_required_inputs({"s1_pre": [], "s1_post": [], "s2_pre": [], "s2_post": []})
    old_scene = {
        "id": "S2_OLD",
        "acquisition_date": "2024-05-15",
        "acquisition_datetime_utc": "2024-05-15T05:00:00Z",
        "cloud_coverage": 2.0,
        "aoi_coverage_percent": 100.0,
        "scl_asset": {"href": "https://example.invalid/pre_scl.tif"},
    }
    post_old_scene = {
        "id": "S2_POST_OLD",
        "acquisition_date": "2024-07-02",
        "acquisition_datetime_utc": "2024-07-02T05:00:00Z",
        "cloud_coverage": 2.0,
        "aoi_coverage_percent": 100.0,
        "scl_asset": {"href": "https://example.invalid/post_scl.tif"},
    }
    with (
        patch("src.acquisition.manager.search_sentinel2_scenes", side_effect=[[old_scene], [post_old_scene]]),
        patch(
            "src.acquisition.manager.inspect_s2_aoi_scl_coverage",
            return_value={"aoi_pixel_count": 100, "valid_pixel_count": 100, "aoi_valid_percent": 100.0, "class_counts": {"4": 100}},
        ),
        patch("src.acquisition.manager.download_sentinel2", return_value=str(tmp_path / "s2_pre.tif")),
        patch.object(
            manager,
            "_inspect_acquired",
            return_value={
                "path": str(tmp_path / "s2_pre.tif"),
                "scene_ids": ["S2_OLD"],
                "acquisition_date": "2024-05-15",
                "bands": ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"],
                "suitable": True,
            },
        ),
    ):
        with pytest.raises(RuntimeError, match="exceeds max_post_age_hours"):
            manager.fetch_remote_missing(decision)


def test_pipeline_blocks_optical_pair_inference_cleanly_without_running_xbd_s12(tmp_path):
    pre_path = tmp_path / "s2_pre.tif"
    post_path = tmp_path / "s2_post.tif"
    pre_path.write_bytes(b"stub")
    post_path.write_bytes(b"stub")
    prep_pre = tmp_path / "s2_pre_4m.tif"
    prep_post = tmp_path / "s2_post_4m.tif"
    prep_pre.write_bytes(b"stub")
    prep_post.write_bytes(b"stub")
    mask_pre = tmp_path / "s2_pre_valid_mask_4m.tif"
    mask_post = tmp_path / "s2_post_valid_mask_4m.tif"
    mask_pre.write_bytes(b"stub")
    mask_post.write_bytes(b"stub")

    manifest_path = tmp_path / "acquisition_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "reference": "Optical Pair Test",
                "sensor_mode": "optical_pair",
                "requested_sensor_mode": "auto_best_available",
                "degraded_from": "paired",
                "degradation_reason": "Sentinel-1 unavailable",
                "area": {"crs": "EPSG:4326", "bounds": [90.0, 26.0, 90.1, 26.1]},
                "inputs": {
                    "s2_pre": {"path": str(pre_path), "scene_ids": ["S2_PRE"], "acquisition_date": "2024-05-25"},
                    "s2_post": {"path": str(post_path), "scene_ids": ["S2_POST"], "acquisition_date": "2024-07-14"},
                },
            }
        ),
        encoding="utf-8",
    )

    request = DisasterRequest(
        location="Optical Block Test",
        pre_date_range=("2024-05-01", "2024-05-31"),
        post_date_range=("2024-07-01", "2024-07-31"),
        aoi=box(90.0, 26.0, 90.1, 26.1),
        sensor_mode="auto_best_available",
        output_dir=tmp_path / "assessment",
    )
    pipeline = DisasterPipeline(request, workspace_root=tmp_path / "workspace")
    prepared_payload = {
        "sensor_mode": "optical_pair",
        "requested_sensor_mode": "auto_best_available",
        "degraded_from": "paired",
        "degradation_reason": "Sentinel-1 unavailable",
        "active_roles": ["s2_pre", "s2_post"],
        "area": {"crs": "EPSG:32646", "bounds": [0, 0, 512, 512]},
        "outputs": {
            "s2_pre": {"path": str(prep_pre), "valid_mask_path": str(mask_pre)},
            "s2_post": {"path": str(prep_post), "valid_mask_path": str(mask_post)},
        },
        "model_input_validation": {
            "passed": True,
            "status": "blocked",
            "inference_compatible": False,
            "inference_block_reason": "No validated single-sensor model is registered for sensor_mode='optical_pair'.",
            "errors": ["No validated single-sensor model is registered for sensor_mode='optical_pair'."],
        },
    }
    with (
        patch.object(pipeline.preprocessing, "_validate_manifest_request"),
        patch.object(pipeline, "_prepare_or_reuse", return_value=(prepared_payload, False)),
    ):
        result = pipeline.run(acquisition_manifest=manifest_path, prepared_output_dir=tmp_path / "prepared")

    assert result["status"] == "blocked"
    assert result["active_sensor_mode"] == "optical_pair"
    assert result["degraded_from"] == "paired"
    assert result["inference_executed"] is False
    assert result["stages"]["preprocessing"]["status"] == "completed"
    assert result["stages"]["inference"]["status"] == "blocked"
    assert "No validated single-sensor model" in result["stages"]["inference"]["errors"][0]
