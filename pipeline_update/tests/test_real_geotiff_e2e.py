"""End-to-end real GeoTIFF integration tests (rasterio + torchgeo + smp + backend raster parser)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin
import torch

from scripts.benchmark_unimodal import (
    evaluate_prediction_directories,
    package_validated_checkpoints,
)
from scripts.train_and_validate_unimodal import verify_xbd_s12_dataset_present
from src.application.disaster_pipeline import DisasterPipeline
from src.application.disaster_request import DisasterRequest
from src.constants import S2_BANDS
from src.inference.from_hub import InferenceFromHub
from src.models.unet import UNetWithInputSkip


def _write_s2_tif(path: Path, data: np.ndarray, *, transform, crs, scene_id: str, acq_date: str) -> None:
    import rasterio

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=data.shape[0],
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=np.nan,
    ) as dst:
        dst.write(data.astype(np.float32))
        dst.descriptions = tuple(S2_BANDS)
        dst.update_tags(scene_id=scene_id, acquisition_date=acq_date, source="sentinel-2-l2a")


def _write_scl_tif(path: Path, scl: np.ndarray, *, transform, crs, scene_id: str) -> None:
    import rasterio

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=scl.shape[0],
        width=scl.shape[1],
        count=1,
        dtype="uint8",
        crs=crs,
        transform=transform,
        nodata=0,
    ) as dst:
        dst.write(scl.astype(np.uint8), 1)
        dst.update_tags(scene_id=scene_id)


def test_real_geotiff_preprocessing_package_inference_and_backend_parse(tmp_path: Path) -> None:
    torch.manual_seed(42)
    rasterio = pytest.importorskip("rasterio")
    pytest.importorskip("torchgeo")
    pytest.importorskip("segmentation_models_pytorch")

    # 1. Define a 512m x 512m AOI in UTM 46N (EPSG:32646) -> exactly 128x128 at 4m target resolution
    utm_crs = CRS.from_epsg(32646)
    minx, miny, maxx, maxy = 250000.0, 2890000.0, 250512.0, 2890512.0
    aoi_bounds = (minx, miny, maxx, maxy)

    # Create source 10m rasters covering a padded 720m x 720m envelope
    src_origin_x = minx - 100.0
    src_origin_y = maxy + 100.0
    src_transform = from_origin(src_origin_x, src_origin_y, 10.0, 10.0)
    src_h, src_w = 72, 72

    rng = np.random.default_rng(7)
    s2_pre_arr = rng.uniform(500.0, 2500.0, size=(len(S2_BANDS), src_h, src_w)).astype(np.float32)
    s2_post_arr = rng.uniform(600.0, 2700.0, size=(len(S2_BANDS), src_h, src_w)).astype(np.float32)

    scl_pre_arr = np.full((src_h, src_w), 4, dtype=np.uint8)  # Vegetation (valid)
    scl_post_arr = np.full((src_h, src_w), 4, dtype=np.uint8)
    # Mark top-left ~25% of source grid inside AOI as high-probability cloud (SCL=9)
    scl_post_arr[10:36, 10:36] = 9

    src_dir = tmp_path / "sources"
    src_dir.mkdir(parents=True)
    s2_pre_fp = src_dir / "s2_pre.tif"
    s2_post_fp = src_dir / "s2_post.tif"
    scl_pre_fp = src_dir / "scl_pre.tif"
    scl_post_fp = src_dir / "scl_post.tif"

    _write_s2_tif(
        s2_pre_fp,
        s2_pre_arr,
        transform=src_transform,
        crs=utm_crs,
        scene_id="S2_PRE_TEST",
        acq_date="2025-01-05",
    )
    _write_s2_tif(
        s2_post_fp,
        s2_post_arr,
        transform=src_transform,
        crs=utm_crs,
        scene_id="S2_POST_TEST",
        acq_date="2025-02-05",
    )
    _write_scl_tif(scl_pre_fp, scl_pre_arr, transform=src_transform, crs=utm_crs, scene_id="S2_PRE_TEST")
    _write_scl_tif(scl_post_fp, scl_post_arr, transform=src_transform, crs=utm_crs, scene_id="S2_POST_TEST")

    acq_manifest = {
        "schema_version": 1,
        "sensor_mode": "optical_pair",
        "requested_sensor_mode": "optical_pair",
        "active_roles": ["s2_pre", "s2_post"],
        "area": {"crs": "EPSG:32646", "bounds": list(aoi_bounds)},
        "scl_policy": {
            "mask_classes": [0, 1, 3, 7, 8, 9, 10, 11],
            "retained_classes": [2, 4, 5, 6],
        },
        "inputs": {
            "s2_pre": {
                "path": str(s2_pre_fp),
                "acquisition_date": "2025-01-05",
                "scene_ids": ["S2_PRE_TEST"],
                "bands": S2_BANDS,
                "crs": "EPSG:32646",
                "dimensions": {"width": src_w, "height": src_h, "count": len(S2_BANDS)},
                "scl": {"source_scene_id": "S2_PRE_TEST", "asset_href": str(scl_pre_fp)},
            },
            "s2_post": {
                "path": str(s2_post_fp),
                "acquisition_date": "2025-02-05",
                "scene_ids": ["S2_POST_TEST"],
                "bands": S2_BANDS,
                "crs": "EPSG:32646",
                "dimensions": {"width": src_w, "height": src_h, "count": len(S2_BANDS)},
                "scl": {"source_scene_id": "S2_POST_TEST", "asset_href": str(scl_post_fp)},
            },
        },
    }
    acq_manifest_path = tmp_path / "acq_manifest.json"
    acq_manifest_path.write_text(json.dumps(acq_manifest, indent=2), encoding="utf-8")

    # 2. Build & validate a real UNetWithInputSkip optical_pair ensemble via benchmark_unimodal
    norm_stats = {
        "s2": {
            "1st": [400.0] * len(S2_BANDS),
            "99th": [3000.0] * len(S2_BANDS),
        }
    }
    loc_net = UNetWithInputSkip(
        encoder_name="resnet34",
        encoder_depth=3,
        encoder_weights=None,
        decoder_channels=(128, 64, 32),
        in_channels=24,
        out_channels=1,
        normalization_stats=norm_stats,
    )
    dmg_net = UNetWithInputSkip(
        encoder_name="resnet34",
        encoder_depth=3,
        encoder_weights=None,
        decoder_channels=(128, 64, 32),
        in_channels=24,
        out_channels=3,
        normalization_stats=norm_stats,
    )
    # Bias final classification layer slightly positive so predictions include intact/damaged buildings
    with torch.no_grad():
        for net, bias_vals in [(loc_net, [2.0]), (dmg_net, [-2.0, 0.5, 2.5])]:
            final_conv = list(net.modules())[-1]
            if hasattr(final_conv, "bias") and final_conv.bias is not None and len(final_conv.bias) == len(bias_vals):
                final_conv.bias.copy_(torch.tensor(bias_vals, dtype=final_conv.bias.dtype))

    raw_loc = tmp_path / "raw_loc"
    raw_dmg = tmp_path / "raw_dmg"
    loc_net.save_pretrained(raw_loc)
    dmg_net.save_pretrained(raw_dmg)

    truth_dir = tmp_path / "eval_truth"
    pred_dir = tmp_path / "eval_pred"
    truth_dir.mkdir()
    pred_dir.mkdir()
    eval_mask = np.array([[0, 1, 2, 99], [0, 1, 2, 1]], dtype=np.uint8)
    np.save(truth_dir / "sample.npy", eval_mask)
    np.save(pred_dir / "sample.npy", eval_mask)
    bench_result = evaluate_prediction_directories(truth_dir, pred_dir)
    assert bench_result.validation_passed is True

    reg_dir = tmp_path / "model_registry"
    package_validated_checkpoints(
        output_dir=reg_dir / "xbd-s12-s2",
        model_id="xbd-s12-s2",
        sensor_mode="optical_pair",
        architecture="unet",
        loc_checkpoint_paths=[raw_loc],
        dmg_checkpoint_paths=[raw_dmg],
        benchmark_result=bench_result,
        normalization_stats=norm_stats,
        aliases=["optical-only"],
    )

    # 3. Execute real DisasterPipeline from acquisition manifest -> UnifiedPreprocessingEngine -> InferenceFromHub
    out_dir = tmp_path / "pipeline_out"
    req = DisasterRequest(
        location="Goalpara E2E",
        aoi=list(aoi_bounds),
        aoi_crs="EPSG:32646",
        pre_date_range=("2025-01-01", "2025-01-15"),
        post_date_range=("2025-02-01", "2025-02-10"),
        sensor_mode="optical_pair",
        allow_masked_pixels=True,
        model_registry_dir=reg_dir,
        output_dir=out_dir,
    )
    pipeline = DisasterPipeline(req, workspace_root=tmp_path / "workspace")
    result = pipeline.run(acquisition_manifest=acq_manifest_path)

    assert result["status"] == "succeeded", result
    prep_stage = result["stages"]["preprocessing"]["metadata"]
    assert prep_stage["model_input_validation"]["inference_compatible"] is False
    assert prep_stage["model_input_validation"]["mask_aware_compatible"] is True
    assert 50.0 < prep_stage["model_input_validation"]["overall_valid_percent"] < 100.0

    inf_stage = result["stages"]["inference"]
    assert inf_stage["status"] == "completed"
    assert inf_stage["metadata"]["masked_pixels"] == 0
    assert inf_stage["metadata"]["imputed_pixels"] > 0
    assert inf_stage["metadata"]["cloud_obscured_percent"] > 0.0

    pred_tif = Path(inf_stage["output_paths"][0])
    assert pred_tif.is_file()
    with rasterio.open(pred_tif) as src:
        assert np.count_nonzero(src.dataset_mask() == 0) == inf_stage["metadata"]["imputed_pixels"]
        validity = src.dataset_mask()
        pred_arr = src.read(1)
        assert pred_arr.shape == (128, 128)
        assert src.crs == utm_crs
        assert inf_stage["metadata"]["imputed_pixels"] > 0
        assert not np.any(pred_arr == 99)
        assert int(np.count_nonzero(np.isin(pred_arr, [0, 1, 2]))) > 0

    # 4. Pass real GeoTIFF through backend raster_parser (with real rasterio)
    backend_dir = str((Path(__file__).resolve().parents[1] / "backend").resolve())
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)
    from app.gis.raster_parser import parse_damage_geotiff, summarize_raster_mask_coverage

    raster_summary = summarize_raster_mask_coverage(str(pred_tif))
    assert raster_summary["total_pixels"] == 128 * 128
    assert raster_summary["masked_pixels"] == int(np.count_nonzero((pred_arr != 0) & (validity == 0)))

    parsed_gdf = parse_damage_geotiff(str(pred_tif))
    assert not parsed_gdf.empty
    assert 99 not in set(parsed_gdf["raster_val"])


def test_train_and_validate_script_reports_missing_xbd_s12_honestly(tmp_path: Path) -> None:
    missing_root = tmp_path / "nonexistent_xbd_s12"
    with pytest.raises(FileNotFoundError, match="DATASET.md"):
        verify_xbd_s12_dataset_present(missing_root)


def test_opt_in_unvalidated_sar_placeholder_override(tmp_path: Path) -> None:
    rasterio = pytest.importorskip("rasterio")
    pytest.importorskip("torchgeo")
    pytest.importorskip("segmentation_models_pytorch")

    # Reject placeholder flag with sar_pair
    with pytest.raises(ValueError, match="sar_pair"):
        DisasterRequest(
            location="Invalid SAR Placeholder",
            aoi=[90.5, 26.1, 90.55, 26.15],
            pre_date_range=("2025-01-01", "2025-01-10"),
            post_date_range=("2025-02-01", "2025-02-10"),
            sensor_mode="sar_pair",
            allow_unvalidated_sar_placeholder=True,
        )

    utm_crs = CRS.from_epsg(32646)
    minx, miny, maxx, maxy = 250000.0, 2890000.0, 250512.0, 2890512.0
    src_transform = from_origin(minx - 100.0, maxy + 100.0, 10.0, 10.0)
    src_h, src_w = 72, 72

    rng = np.random.default_rng(11)
    s2_pre_arr = rng.uniform(500.0, 2500.0, size=(len(S2_BANDS), src_h, src_w)).astype(np.float32)
    s2_post_arr = rng.uniform(600.0, 2700.0, size=(len(S2_BANDS), src_h, src_w)).astype(np.float32)
    scl_pre_arr = np.full((src_h, src_w), 4, dtype=np.uint8)
    scl_post_arr = np.full((src_h, src_w), 4, dtype=np.uint8)
    scl_post_arr[12:32, 12:32] = 9  # cloud quadrant

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    s2_pre_fp = src_dir / "s2_pre.tif"
    s2_post_fp = src_dir / "s2_post.tif"
    scl_pre_fp = src_dir / "scl_pre.tif"
    scl_post_fp = src_dir / "scl_post.tif"
    _write_s2_tif(s2_pre_fp, s2_pre_arr, transform=src_transform, crs=utm_crs, scene_id="PRE_1", acq_date="2025-01-05")
    _write_s2_tif(s2_post_fp, s2_post_arr, transform=src_transform, crs=utm_crs, scene_id="POST_1", acq_date="2025-02-05")
    _write_scl_tif(scl_pre_fp, scl_pre_arr, transform=src_transform, crs=utm_crs, scene_id="PRE_1")
    _write_scl_tif(scl_post_fp, scl_post_arr, transform=src_transform, crs=utm_crs, scene_id="POST_1")

    acq_manifest_path = tmp_path / "acq_manifest.json"
    acq_manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "sensor_mode": "optical_pair",
                "area": {"crs": "EPSG:32646", "bounds": [minx, miny, maxx, maxy]},
                "scl_policy": {"mask_classes": [0, 1, 3, 7, 8, 9, 10, 11], "retained_classes": [2, 4, 5, 6]},
                "inputs": {
                    "s2_pre": {
                        "path": str(s2_pre_fp),
                        "acquisition_date": "2025-01-05",
                        "scene_ids": ["PRE_1"],
                        "bands": S2_BANDS,
                        "crs": "EPSG:32646",
                        "dimensions": {"width": src_w, "height": src_h, "count": len(S2_BANDS)},
                        "scl": {"source_scene_id": "PRE_1", "asset_href": str(scl_pre_fp)},
                    },
                    "s2_post": {
                        "path": str(s2_post_fp),
                        "acquisition_date": "2025-02-05",
                        "scene_ids": ["POST_1"],
                        "bands": S2_BANDS,
                        "crs": "EPSG:32646",
                        "dimensions": {"width": src_w, "height": src_h, "count": len(S2_BANDS)},
                        "scl": {"source_scene_id": "POST_1", "asset_href": str(scl_post_fp)},
                    },
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Normal optical_pair (flag omitted/False) MUST stay blocked without a validated unimodal model
    blocked_req = DisasterRequest(
        location="Protected Default",
        aoi=[minx, miny, maxx, maxy],
        aoi_crs="EPSG:32646",
        pre_date_range=("2025-01-01", "2025-01-15"),
        post_date_range=("2025-02-01", "2025-02-10"),
        sensor_mode="optical_pair",
        allow_masked_pixels=True,
        output_dir=tmp_path / "blocked_out",
    )
    blocked_res = DisasterPipeline(blocked_req, workspace_root=tmp_path / "ws_blocked").run(
        acquisition_manifest=acq_manifest_path
    )
    assert blocked_res["status"] == "blocked"

    # Build real 28-channel xbd-s12-like local models and verify SAR slot == 0.5
    norm_stats = {
        "s1": {"1st": [-25.0, -30.0], "99th": [0.0, -5.0]},
        "s2": {"1st": [400.0] * len(S2_BANDS), "99th": [3000.0] * len(S2_BANDS)},
    }
    loc_28 = UNetWithInputSkip(
        encoder_name="resnet34",
        encoder_depth=3,
        encoder_weights=None,
        decoder_channels=(128, 64, 32),
        in_channels=28,
        out_channels=1,
        normalization_stats=norm_stats,
    )
    dmg_28 = UNetWithInputSkip(
        encoder_name="resnet34",
        encoder_depth=3,
        encoder_weights=None,
        decoder_channels=(128, 64, 32),
        in_channels=28,
        out_channels=3,
        normalization_stats=norm_stats,
    )
    with torch.no_grad():
        for net, bias_vals in [(loc_28, [2.0]), (dmg_28, [-2.0, 0.5, 2.5])]:
            final_conv = list(net.modules())[-1]
            if hasattr(final_conv, "bias") and final_conv.bias is not None and len(final_conv.bias) == len(bias_vals):
                final_conv.bias.copy_(torch.tensor(bias_vals, dtype=final_conv.bias.dtype))
    loc_dir = tmp_path / "hub28_loc"
    dmg_dir = tmp_path / "hub28_dmg"
    loc_28.save_pretrained(loc_dir)
    dmg_28.save_pretrained(dmg_dir)

    seen_sar_values: list[float] = []
    infer = InferenceFromHub(loc_models=[str(loc_dir)], dmg_models=[str(dmg_dir)], stats=norm_stats)
    orig_forward = infer._forward_ensemble

    def spy_forward(img, models, loc_dmg):
        if loc_dmg == "loc":
            # Verify S1 slots [0:2] and [14:16] are constant 0.5
            seen_sar_values.append(float(img[:, :2].min().item()))
            seen_sar_values.append(float(img[:, :2].max().item()))
            seen_sar_values.append(float(img[:, 14:16].min().item()))
            seen_sar_values.append(float(img[:, 14:16].max().item()))
        return orig_forward(img, models, loc_dmg)

    opt_in_req = DisasterRequest(
        location="Experimental Preview",
        aoi=[minx, miny, maxx, maxy],
        aoi_crs="EPSG:32646",
        pre_date_range=("2025-01-01", "2025-01-15"),
        post_date_range=("2025-02-01", "2025-02-10"),
        sensor_mode="optical_pair",
        allow_masked_pixels=True,
        allow_unvalidated_sar_placeholder=True,
        force_full_predictions=False,
        output_dir=tmp_path / "preview_out",
    )
    with patch.object(infer, "_forward_ensemble", side_effect=spy_forward):
        pipeline = DisasterPipeline(
            opt_in_req,
            workspace_root=tmp_path / "ws_preview",
            inference_factory=lambda: infer,
        )
        res = pipeline.run(acquisition_manifest=acq_manifest_path)

    assert res["status"] == "succeeded", res
    assert seen_sar_values and all(abs(v - 0.5) < 1e-6 for v in seen_sar_values)
    inf_stage = res["stages"]["inference"]
    assert inf_stage["metadata"]["experimental_sar_placeholder"] is True
    assert inf_stage["metadata"]["validated"] is False
    assert "UNVALIDATED EXPERIMENTAL PREVIEW" in inf_stage["metadata"]["provenance_banner"]
    dmg_tif = Path(inf_stage["output_paths"][0])
    loc_tif = Path(inf_stage["metadata"]["localization_mask_path"])
    assert dmg_tif.is_file() and loc_tif.is_file()

    with rasterio.open(dmg_tif) as ds:
        tags = ds.tags()
        assert tags["experimental_sar_placeholder"] == "true"
        assert tags["validated"] == "false"
        assert "UNVALIDATED EXPERIMENTAL PREVIEW" in tags["provenance_warning"]
        arr = ds.read(1)
        assert int(np.count_nonzero(arr == 99)) == inf_stage["metadata"]["masked_pixels"]

    # Backend summary/provenance extraction picks up GeoTIFF experimental stamp
    backend_dir = str((Path(__file__).resolve().parents[1] / "backend").resolve())
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)
    from app.gis.raster_parser import summarize_raster_mask_coverage
    from app.routers.api import _extract_provenance_from_metadata

    prov = _extract_provenance_from_metadata(None, summarize_raster_mask_coverage(str(dmg_tif)), None)
    assert prov["experimental_sar_placeholder"] is True
    assert prov["validated"] is False
    assert "UNVALIDATED EXPERIMENTAL PREVIEW" in prov["provenance_banner"]
