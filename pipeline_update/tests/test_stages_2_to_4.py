"""Verification tests for Stages 2 through 4 (unimodal gating, mask-safe inference, CDSE NRT, poller)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn

from scripts.benchmark_unimodal import (
    build_validated_model_manifest,
    evaluate_confusion_metrics,
    evaluate_prediction_directories,
    package_validated_checkpoints,
    write_model_manifest,
)
from src.acquisition.manager import AcquisitionManager
from src.acquisition.nrt_monitor import NrtAoiMonitor, NrtWatchTarget
from src.acquisition.providers.cdse_nrt import search_cdse_s1_scenes, search_cdse_s2_scenes
from src.application.cli import load_disaster_request
from src.application.disaster_pipeline import DisasterPipeline
from src.application.disaster_request import DisasterRequest
from src.inference.from_hub import InferenceFromHub, _forward_model_list, predict_array_with_masks
from src.inference.registry import check_model_for_inputs, load_registry_from_dir

_HAS_SMP = importlib.util.find_spec("segmentation_models_pytorch") is not None


class _DummySegModel(nn.Module):
    """Lightweight deterministic PyTorch module mimicking loc/dmg model outputs."""

    def __init__(self, out_channels: int, bias_cls: int = 0) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.bias_cls = bias_cls

    def forward(self, x: torch.Tensor, x_post: torch.Tensor | None = None) -> torch.Tensor:
        b, _, h, w = x.shape
        out = torch.full((b, self.out_channels, h, w), -4.0, dtype=torch.float32, device=x.device)
        # Assert no NaNs ever arrive inside the forward pass
        assert torch.isfinite(x).all(), "Model forward pass received non-finite values!"
        if x_post is not None:
            assert torch.isfinite(x_post).all()
        if self.out_channels == 1:
            out[:, 0, :, :] = 4.0  # Positive localization logit
        else:
            out[:, self.bias_cls, :, :] = 4.0
        return out


class _FakeHttpResponse:
    def __init__(self, payload: dict, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict:
        return self._payload


def test_stage2_benchmark_metrics_and_validation_gate(tmp_path: Path) -> None:
    truth = np.array(
        [
            [0, 1, 2, 99],
            [0, 1, 2, 99],
        ],
        dtype=np.int64,
    )
    good_pred = np.array(
        [
            [0, 1, 2, 0],
            [0, 1, 2, 1],
        ],
        dtype=np.int64,
    )
    res_good = evaluate_confusion_metrics(truth, good_pred)
    assert res_good.ignored_masked_pixels == 2
    assert res_good.evaluated_pixels == 6
    assert res_good.f1_loc == 1.0
    assert res_good.f1_dmg == 1.0
    assert res_good.f1_final == 1.0
    assert res_good.validation_passed is True

    bad_pred = np.zeros_like(truth)
    res_bad = evaluate_confusion_metrics(truth, bad_pred)
    assert res_bad.f1_loc == 0.0
    assert res_bad.validation_passed is False

    t_dir = tmp_path / "truth"
    p_dir = tmp_path / "pred"
    t_dir.mkdir()
    p_dir.mkdir()
    np.save(t_dir / "tile_001.npy", truth)
    np.save(p_dir / "tile_001.npy", good_pred)
    dir_res = evaluate_prediction_directories(t_dir, p_dir)
    assert dir_res.num_samples == 1
    assert dir_res.validation_passed is True


def test_stage2_package_checkpoints_and_dynamic_registry(tmp_path: Path) -> None:
    truth = np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int64)
    perfect = evaluate_confusion_metrics(truth, truth)
    failed = evaluate_confusion_metrics(truth, np.zeros_like(truth))

    # Validation gate refuses to mark failing benchmark as validated
    failed_manifest = build_validated_model_manifest(
        model_id="xbd-s12-s2",
        sensor_mode="optical_pair",
        architecture="unet",
        loc_checkpoints=[str(tmp_path / "loc_0")],
        dmg_checkpoints=[str(tmp_path / "dmg_0")],
        benchmark_result=failed,
    )
    assert failed_manifest["validation_passed"] is False
    assert failed_manifest["validated_on_xbd_s12"] is False
    fail_reg = tmp_path / "fail_reg" / "xbd-s12-s2"
    write_model_manifest(failed_manifest, fail_reg)
    failed_ok, _, failed_spec = check_model_for_inputs(
        None, ("s2_pre", "s2_post"), sensor_mode="optical_pair", registry_dir=tmp_path / "fail_reg"
    )
    assert failed_ok is False
    assert failed_spec is not None and failed_spec.validated_on_xbd_s12 is False

    if _HAS_SMP:
        from src.models.siamese import SiameseUnetLateFusion
        from src.models.unet import UNetWithInputSkip

        loc_model = UNetWithInputSkip(encoder_name="resnet34", encoder_weights=None, in_channels=24, out_channels=1)
        dmg_model = UNetWithInputSkip(encoder_name="resnet34", encoder_weights=None, in_channels=24, out_channels=3)
        loc_src = tmp_path / "raw_loc"
        dmg_src = tmp_path / "raw_dmg"
        loc_model.save_pretrained(loc_src)
        dmg_model.save_pretrained(dmg_src)

        try:
            package_validated_checkpoints(
                output_dir=tmp_path / "blocked_reg",
                model_id="xbd-s12-s2",
                sensor_mode="optical_pair",
                architecture="unet",
                loc_checkpoint_paths=[loc_src],
                dmg_checkpoint_paths=[dmg_src],
                benchmark_result=failed,
            )
            raise AssertionError("Expected validation gate to refuse failing benchmark.")
        except ValueError as exc:
            assert "Validation gate failed" in str(exc)

        reg_dir = tmp_path / "validated_reg" / "xbd-s12-s2"
        manifest_path = package_validated_checkpoints(
            output_dir=reg_dir,
            model_id="xbd-s12-s2",
            sensor_mode="optical_pair",
            architecture="unet",
            loc_checkpoint_paths=[loc_src],
            dmg_checkpoint_paths=[dmg_src],
            benchmark_result=perfect,
            normalization_stats={"s2": {"1st": [0.0] * 12, "99th": [1.0] * 12}},
            aliases=["optical-only"],
        )
    else:
        reg_dir = tmp_path / "validated_reg" / "xbd-s12-s2"
        loc_src = reg_dir / "loc_0"
        dmg_src = reg_dir / "dmg_0"
        loc_src.mkdir(parents=True)
        dmg_src.mkdir(parents=True)
        torch.save({"in_channels": 24, "classes": 1}, loc_src / "weights.pt")
        torch.save({"in_channels": 24, "classes": 3}, dmg_src / "weights.pt")
        manifest_path = write_model_manifest(
            build_validated_model_manifest(
                model_id="xbd-s12-s2",
                sensor_mode="optical_pair",
                architecture="unet",
                loc_checkpoints=[str(loc_src)],
                dmg_checkpoints=[str(dmg_src)],
                benchmark_result=perfect,
                normalization_stats={"s2": {"1st": [0.0] * 12, "99th": [1.0] * 12}},
                aliases=["optical-only"],
            ),
            reg_dir,
        )

    assert manifest_path.is_file()

    # Static registry still blocks unimodal mode
    static_ok, _, _ = check_model_for_inputs(None, ("s2_pre", "s2_post"), sensor_mode="optical_pair")
    assert static_ok is False

    # Passing registry_dir unlocks validated xbd-s12-s2
    specs = load_registry_from_dir(tmp_path / "validated_reg")
    assert len(specs) == 1
    assert specs[0].validated_on_xbd_s12 is True
    dyn_ok, reason, spec = check_model_for_inputs(
        None,
        ("s2_pre", "s2_post"),
        sensor_mode="optical_pair",
        registry_dir=tmp_path / "validated_reg",
    )
    assert dyn_ok is True, reason
    assert spec is not None
    assert spec.model_id == "xbd-s12-s2"
    assert len(spec.loc_checkpoints) == 1
    assert len(spec.dmg_checkpoints) == 1


def test_stage3_unimodal_architectures_and_mask_safe_class_99() -> None:
    if _HAS_SMP:
        from src.models.siamese import SiameseUnetLateFusion
        from src.models.unet import UNetWithInputSkip

        s2_unet = UNetWithInputSkip(encoder_name="resnet34", encoder_weights=None, in_channels=24, out_channels=1).eval()
        s2_siamese = SiameseUnetLateFusion(encoder_name="resnet34", encoder_weights=None, in_channels=12, out_channels=3).eval()
        s1_unet = UNetWithInputSkip(encoder_name="resnet34", encoder_weights=None, in_channels=4, out_channels=1).eval()
        s1_siamese = SiameseUnetLateFusion(encoder_name="resnet34", encoder_weights=None, in_channels=2, out_channels=3).eval()
    else:
        s2_unet = _DummySegModel(1)
        s2_siamese = _DummySegModel(3, bias_cls=2)
        s1_unet = _DummySegModel(1)
        s1_siamese = _DummySegModel(3, bias_cls=2)

    x_s2 = torch.rand(1, 24, 32, 32)
    x_s1 = torch.rand(1, 4, 32, 32)
    assert _forward_model_list(x_s2, [s2_unet], "unet").shape == (1, 1, 32, 32)
    assert _forward_model_list(x_s2, [s2_siamese], "siamese").shape == (1, 3, 32, 32)
    assert _forward_model_list(x_s1, [s1_unet], "unet").shape == (1, 1, 32, 32)
    assert _forward_model_list(x_s1, [s1_siamese], "siamese").shape == (1, 3, 32, 32)

    # Mask-safe prediction: NaN inside masked pixels + allow_masked_pixels=True -> stamps class 99
    img = torch.ones(1, 24, 8, 8)
    valid_mask = torch.ones(1, 8, 8, dtype=torch.bool)
    valid_mask[0, :2, :3] = False
    img[:, :, ~valid_mask[0]] = float("nan")

    locs = [_DummySegModel(1)]
    dmgs = [_DummySegModel(3, bias_cls=2)]  # predicts class 2 (Damaged) on valid pixels

    # Strict mode rejects masked pixels
    try:
        predict_array_with_masks(img, locs, dmgs, valid_mask=valid_mask, allow_masked_pixels=False)
        raise AssertionError("Expected masked pixels to be rejected when allow_masked_pixels=False.")
    except ValueError as exc:
        assert "Masked pixels" in str(exc)

    # Mask-aware mode stamps exact 99 on masked pixels and keeps valid pixels intact
    out = predict_array_with_masks(img, locs, dmgs, valid_mask=valid_mask, allow_masked_pixels=True)
    assert out.shape == (1, 8, 8)
    assert out.dtype == np.uint8
    assert np.all(out[0, :2, :3] == 99)
    assert np.all(out[0, 2:, :] == 2)


def test_stage3_pipeline_dispatch_with_validated_unimodal_registry(tmp_path: Path) -> None:
    reg_root = tmp_path / "registry"
    manifest_dir = reg_root / "xbd-s12-s2"
    manifest_dir.mkdir(parents=True)
    loc_ckpt = manifest_dir / "loc_0"
    dmg_ckpt = manifest_dir / "dmg_0"
    loc_ckpt.mkdir()
    dmg_ckpt.mkdir()
    (manifest_dir / "model_manifest.json").write_text(
        json.dumps(
            {
                "model_id": "xbd-s12-s2",
                "sensor_mode": "optical_pair",
                "required_roles": ["s2_pre", "s2_post"],
                "supports_validity_masks": True,
                "validation_passed": True,
                "validated_on_xbd_s12": True,
                "loc_checkpoints": [str(loc_ckpt)],
                "dmg_checkpoints": [str(dmg_ckpt)],
            }
        ),
        encoding="utf-8",
    )

    prep_dir = tmp_path / "workspace" / "preprocessed"
    prep_dir.mkdir(parents=True)
    s2_pre = prep_dir / "s2_pre_4m.tif"
    s2_post = prep_dir / "s2_post_4m.tif"
    s2_pre.write_bytes(b"fake")
    s2_post.write_bytes(b"fake")
    manifest_file = tmp_path / "acq_manifest.json"
    manifest_file.write_text(
        json.dumps(
            {
                "sensor_mode": "optical_pair",
                "active_roles": ["s2_pre", "s2_post"],
                "area": {"crs": "EPSG:4326", "bounds": [90.4, 26.0, 90.6, 26.2]},
                "inputs": {
                    "s2_pre": {"path": str(s2_pre), "acquisition_date": "2025-01-05"},
                    "s2_post": {"path": str(s2_post), "acquisition_date": "2025-02-05"},
                },
            }
        ),
        encoding="utf-8",
    )

    # Config loader validates new Stage 3/4 fields cleanly
    cfg_path = tmp_path / "req.json"
    cfg_path.write_text(
        json.dumps(
            {
                "location": "Goalpara",
                "aoi": [90.4, 26.0, 90.6, 26.2],
                "pre_date_range": ["2025-01-01", "2025-01-15"],
                "post_date_range": ["2025-02-01", "2025-02-10"],
                "sensor_mode": "optical_pair",
                "allow_masked_pixels": True,
                "model_registry_dir": str(reg_root),
                "s1_provider": "cdse",
                "s2_provider": "auto",
                "output_dir": str(tmp_path / "out"),
            }
        ),
        encoding="utf-8",
    )
    req = load_disaster_request(cfg_path)
    assert req.allow_masked_pixels is True
    assert req.s1_provider == "cdse"
    assert req.s2_provider == "auto"

    recorded_calls: list[dict] = []

    class _FakeInference:
        def run_inference_for_roles(self, role_paths, *, output_fp, sensor_mode, allow_masked_pixels):
            recorded_calls.append(
                {
                    "roles": sorted(role_paths.keys()),
                    "sensor_mode": sensor_mode,
                    "allow_masked_pixels": allow_masked_pixels,
                }
            )
            Path(output_fp).write_bytes(b"tif")
            return {
                "masked_pixels": 12,
                "total_pixels": 100,
                "cloud_obscured_percent": 12.0,
            }

    pipeline = DisasterPipeline(req, workspace_root=tmp_path / "workspace", inference_factory=_FakeInference)
    fake_decision = {
        "active_sensor_mode": "optical_pair",
        "active_roles": ["s2_pre", "s2_post"],
        "roles": {
            "s2_pre": {"status": "available", "path": str(s2_pre), "selection": {"scene_id": "S2_PRE"}},
            "s2_post": {"status": "available", "path": str(s2_post), "selection": {"scene_id": "S2_POST"}},
        },
    }
    with (
        patch.object(pipeline.manager, "discover_local_inputs", return_value={}),
        patch.object(pipeline.manager, "decide_required_inputs", return_value=fake_decision),
        patch.object(pipeline.manager, "fetch_remote_missing", return_value=fake_decision),
        patch.object(pipeline.manager, "write_acquisition_manifest", return_value=manifest_file),
        patch.object(
            pipeline.preprocessing,
            "prepare_from_manifest",
            return_value={
                "sensor_mode": "optical_pair",
                "active_roles": ["s2_pre", "s2_post"],
                "outputs": {
                    "s2_pre": {"path": str(s2_pre)},
                    "s2_post": {"path": str(s2_post)},
                },
                "model_input_validation": {
                    "passed": False,
                    "inference_compatible": False,
                    "mask_aware_compatible": True,
                    "overall_valid_percent": 88.0,
                },
            },
        ),
        patch("src.inference.from_file.validate_inference_inputs", return_value={"s2_pre": {}, "s2_post": {}}),
        patch("src.application.disaster_pipeline.rasterio", None),
    ):
        result = pipeline.run()

    assert result["status"] == "succeeded", result
    assert recorded_calls == [
        {"roles": ["s2_post", "s2_pre"], "sensor_mode": "optical_pair", "allow_masked_pixels": True}
    ]
    assert result["stages"]["inference"]["metadata"]["sensor_mode"] == "optical_pair"
    assert result["stages"]["inference"]["metadata"]["allow_masked_pixels"] is True
    assert result["stages"]["inference"]["metadata"]["cloud_obscured_percent"] == 12.0


def test_stage4_cdse_stac_search_and_provider_fallback(tmp_path: Path) -> None:
    stac_s2 = {
        "features": [
            {
                "id": "S2A_MSIL2A_20250205T043001_N0511_R090_T46RBN",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[90.3, 25.9], [90.7, 25.9], [90.7, 26.3], [90.3, 26.3], [90.3, 25.9]]],
                },
                "properties": {
                    "datetime": "2025-02-05T04:30:01Z",
                    "created": "2025-02-05T05:10:00Z",
                    "eo:cloud_cover": 8.5,
                    "product:timeliness": "NRT-3h",
                },
                "assets": {
                    **{b: {"href": f"https://cdse.example/{b}.tif"} for b in [
                        "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"
                    ]},
                    "SCL": {"href": "https://cdse.example/SCL.tif"},
                },
            }
        ]
    }
    scenes_s2 = search_cdse_s2_scenes(
        start_date="2025-02-01",
        end_date="2025-02-10",
        aoi=[90.4, 26.0, 90.6, 26.2],
        http_post=lambda url, json, headers, timeout: _FakeHttpResponse(stac_s2),
    )
    assert len(scenes_s2) == 1
    assert scenes_s2[0]["provider"] == "cdse"
    assert scenes_s2[0]["acquisition_datetime_utc"] == "2025-02-05T04:30:01Z"
    assert scenes_s2[0]["timeliness"] == "NRT-3h"
    assert scenes_s2[0]["aoi_coverage_percent"] == 100.0
    assert scenes_s2[0]["scl_asset"]["href"] == "https://cdse.example/SCL.tif"

    stac_s1 = {
        "features": [
            {
                "id": "S1A_IW_GRDH_1SDV_20250205T114500",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[90.3, 25.9], [90.7, 25.9], [90.7, 26.3], [90.3, 26.3], [90.3, 25.9]]],
                },
                "properties": {
                    "datetime": "2025-02-05T11:45:00Z",
                    "sat:relative_orbit": 114,
                    "sat:orbit_state": "descending",
                    "product:timeliness": "NRT-3h",
                },
                "assets": {
                    "VV": {"href": "https://cdse.example/VV.tif"},
                    "VH": {"href": "https://cdse.example/VH.tif"},
                },
            }
        ]
    }
    scenes_s1 = search_cdse_s1_scenes(
        start_date="2025-02-01",
        end_date="2025-02-10",
        aoi=[90.4, 26.0, 90.6, 26.2],
        orbit_number=114,
        direction="DESCENDING",
        http_post=lambda url, json, headers, timeout: _FakeHttpResponse(stac_s1),
    )
    assert len(scenes_s1) == 1
    assert scenes_s1[0]["relative_orbit"] == 114
    assert scenes_s1[0]["orbit_direction"] == "DESCENDING"

    # Verify AcquisitionManager with s2_provider='auto' falls back cleanly to Earth Search if CDSE returns empty
    req = DisasterRequest(
        location="Goalpara",
        aoi=[90.4, 26.0, 90.6, 26.2],
        pre_date_range=("2025-01-01", "2025-01-10"),
        post_date_range=("2025-02-01", "2025-02-10"),
        sensor_mode="optical_pair",
        s2_provider="auto",
        output_dir=tmp_path / "out",
    )
    manager = AcquisitionManager(req, db_path=tmp_path / "cat.db")
    es_scene = {
        "id": "S2B_ES_FALLBACK",
        "acquisition_date": "2025-02-06",
        "acquisition_datetime_utc": "2025-02-06T04:30:00Z",
        "cloud_coverage": 5.0,
        "aoi_coverage_percent": 100.0,
        "scl_asset": {"href": "https://example.invalid/scl.tif"},
    }
    es_path = tmp_path / "es.tif"
    es_path.write_bytes(b"es")
    with (
        patch("src.acquisition.manager.search_cdse_s2_scenes", return_value=[]),
        patch("src.acquisition.manager.search_sentinel2_scenes", return_value=[es_scene]),
        patch(
            "src.acquisition.manager.inspect_s2_aoi_scl_coverage",
            return_value={"aoi_pixel_count": 100, "valid_pixel_count": 100, "aoi_valid_percent": 100.0, "class_counts": {"4": 100}},
        ),
        patch("src.acquisition.manager.download_sentinel2", return_value=es_path),
    ):
        selected, output_path, freshness = manager._acquire_s2_remote(
            role="s2_post",
            start_day="2025-02-01",
            end_day="2025-02-10",
            reference="2025-02-06",
            output_dir=tmp_path,
            selection_policy="latest_valid",
            strict_freshness=False,
            s2_provider="auto",
        )
    assert selected["id"] == "S2B_ES_FALLBACK"
    assert output_path == es_path
    assert freshness["acquisition_datetime_utc"] == "2025-02-06T04:30:00Z"


def test_stage4_nrt_monitor_idempotency_and_alerts(tmp_path: Path) -> None:
    webhook_payloads: list[dict] = []

    def fake_pipeline_runner(req: DisasterRequest) -> dict:
        return {
            "status": "completed",
            "stages": {
                "acquisition": {
                    "metadata": {
                        "sensor_mode": "sar_pair",
                        "degraded_from": "paired",
                        "selection": {
                            "s1_post": {
                                "scene_id": "S1A_POST_20250206",
                                "acquisition_datetime_utc": "2025-02-06T11:40:00Z",
                            }
                        },
                        "freshness": {
                            "s1_post": {
                                "acquisition_datetime_utc": "2025-02-06T11:40:00Z",
                                "image_age_hours": 1.5,
                                "stale_against_max_post_age": False,
                            }
                        },
                    }
                },
                "preprocessing": {"metadata": {"sensor_mode": "sar_pair", "degraded_from": "paired"}},
                "inference": {
                    "output_paths": [str(tmp_path / "damage_map.tif")],
                    "metadata": {
                        "sensor_mode": "sar_pair",
                        "degraded_from": "paired",
                        "cloud_obscured_percent": 0.0,
                    },
                },
            },
        }

    def fake_post(url: str, json: dict, timeout: float):
        webhook_payloads.append({"url": url, "payload": json})
        return _FakeHttpResponse({"status": "SUCCESS"}, 200)

    monitor = NrtAoiMonitor(
        catalog_db_path=tmp_path / "nrt.db",
        pipeline_runner=fake_pipeline_runner,
        http_post=fake_post,
    )
    target = NrtWatchTarget(
        aoi_id="goalpara-01",
        aoi=[90.4, 26.0, 90.6, 26.2],
        pre_date_range=("2025-01-01", "2025-01-15"),
        post_date_range=("2025-02-01", "2025-02-07"),
        webhook_url="http://localhost:8000/api/v1/severity/ingest-assessment",
    )

    first = monitor.poll_target(target)
    assert first["status"] == "completed"
    assert first["webhook_delivered"] is True
    event_types = [a["event_type"] for a in first["alerts"]]
    assert "DEGRADED_TO_SAR" in event_types
    assert "NEW_ASSESSMENT_READY" in event_types
    assert len(webhook_payloads) == 1

    # Second poll for identical scene_id skips duplicate execution and webhook push
    second = monitor.poll_target(target)
    assert second["status"] == "skipped_duplicate"
    assert len(webhook_payloads) == 1
    assert len(monitor.catalog.list_nrt_runs("goalpara-01")) == 1

    # Verify cloudy rejection alert generation
    cloudy_monitor = NrtAoiMonitor(
        catalog_db_path=tmp_path / "nrt_cloudy.db",
        pipeline_runner=lambda _req: {
            "status": "failed",
            "stages": {
                "acquisition": {
                    "errors": ["No Sentinel-2 scene met min_aoi_valid_percent>=60% over the AOI."],
                    "metadata": {},
                }
            },
        },
    )
    cloudy_res = cloudy_monitor.poll_target(target)
    assert cloudy_res["alerts"][0]["event_type"] == "INSUFFICIENT_DATA_CLOUDY"
