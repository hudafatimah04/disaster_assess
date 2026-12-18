import json

import numpy as np
import pytest
import rasterio
from affine import Affine
from shapely.geometry import Polygon, box, mapping

from src.application.disaster_pipeline import DisasterPipeline
from src.application.disaster_request import DisasterRequest
from src.constants import S1_BANDS, S2_BANDS
from src.preprocessing import UnifiedPreprocessingEngine

AOI_BOUNDS = [262140.0, 2897358.0, 262652.0, 2897870.0]
SOURCE_TRANSFORM = Affine(10, 0, 262130, 0, -10, 2897880)
SCENE_IDS = {
    "s1_pre": "S1A_PRE",
    "s1_post": "S1A_POST",
    "s2_pre": "S2A_PRE",
    "s2_post": "S2A_POST",
}


def _write_source(path, role, bands):
    is_s1 = role.startswith("s1")
    count = len(bands)
    y, x = np.indices((53, 53), dtype=np.float32)
    values = np.stack([100 + index * 100 + x * 2 + y for index in range(count)]).astype(np.float32)
    profile = {
        "driver": "GTiff",
        "width": 53,
        "height": 53,
        "count": count,
        "dtype": "float32",
        "crs": "EPSG:32646",
        "transform": SOURCE_TRANSFORM,
        "nodata": -np.inf if is_s1 else 0,
    }
    with rasterio.open(path, "w", **profile) as output:
        output.write(values)
        for index, name in enumerate(bands, 1):
            output.set_band_description(index, name)
        tags = {
            "acquisition_date": "2024-05-29" if role.endswith("pre") else "2024-07-16",
            "source": "synthetic test source",
        }
        if is_s1:
            tags["scene_ids"] = json.dumps([SCENE_IDS[role]])
        else:
            tags["scene_id"] = SCENE_IDS[role]
        output.update_tags(**tags)
    return values


def _create_manifest(tmp_path):
    input_records = {}
    for role in ("s1_pre", "s1_post", "s2_pre", "s2_post"):
        bands = S1_BANDS if role.startswith("s1") else S2_BANDS
        path = tmp_path / f"{role}.tif"
        _write_source(path, role, bands)
        date = "2024-05-29" if role.endswith("pre") else "2024-07-16"
        input_records[role] = {
            "path": str(path.relative_to(tmp_path)),
            "scene_ids": [SCENE_IDS[role]],
            "acquisition_date": date,
            "bands": bands,
            "crs": "EPSG:32646",
            "dimensions": {"width": 53, "height": 53, "count": len(bands)},
            "scl": None,
        }

    for role in ("s2_pre", "s2_post"):
        scl_path = tmp_path / f"{role}_scl.tif"
        scl_data = np.full((27, 27), 4, dtype=np.uint8)
        if role == "s2_post":
            scl_data[10, 10] = 3
        with rasterio.open(
            scl_path,
            "w",
            driver="GTiff",
            width=27,
            height=27,
            count=1,
            dtype="uint8",
            crs="EPSG:32646",
            transform=Affine(20, 0, 262120, 0, -20, 2897890),
            nodata=0,
        ) as output:
            output.write(scl_data, 1)
        input_records[role]["scl"] = {
            "source_scene_id": SCENE_IDS[role],
            "asset_href": str(scl_path),
        }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "reference": "synthetic preprocessing test",
                "area": {"crs": "EPSG:32646", "bounds": AOI_BOUNDS},
                "inputs": input_records,
                "scl_policy": {
                    "mask_classes": [0, 1, 3, 7, 8, 9, 10, 11],
                    "retained_classes": [2, 4, 5, 6],
                },
            }
        ),
        encoding="utf-8",
    )
    return manifest_path


def test_preprocesses_four_aligned_rasters_and_masks_scl_cloud_shadow(tmp_path):
    manifest_path = _create_manifest(tmp_path)
    output_dir = tmp_path / "prepared"
    metadata = UnifiedPreprocessingEngine().prepare_from_manifest(
        manifest_path,
        output_dir,
        project_root=tmp_path,
    )

    reference = None
    for role in ("s1_pre", "s1_post", "s2_pre", "s2_post"):
        path = output_dir / f"{role}_4m.tif"
        with rasterio.open(path) as dataset:
            grid = (dataset.width, dataset.height, dataset.crs, dataset.transform)
            if reference is None:
                reference = grid
            else:
                assert grid == reference
            expected_bands = S1_BANDS if role.startswith("s1") else S2_BANDS
            assert list(dataset.descriptions) == expected_bands
            assert dataset.dtypes == ("float32",) * len(expected_bands)
            assert np.isnan(dataset.nodata)
            valid = dataset.dataset_mask() > 0
            data = dataset.read()
            assert np.isfinite(data[:, valid]).all()
            assert np.isnan(data[:, ~valid]).all()
            assert all(np.std(data[index][valid]) > 0 for index in range(len(expected_bands)))

    with rasterio.open(output_dir / "s2_pre_4m.tif") as pre:
        assert pre.dataset_mask().all()
    with rasterio.open(output_dir / "s2_post_4m.tif") as post:
        assert not post.dataset_mask().all()
        assert np.count_nonzero(post.dataset_mask()) < 128 * 128
    assert metadata["outputs"]["s2_post"]["scl_class_counts_on_target_grid"]["3"] > 0
    assert metadata["outputs"]["s2_post"]["scl_class_counts_on_native_grid"]["3"] == 1
    assert metadata["outputs"]["s2_post"]["scl_valid_data_percent_on_native_grid"] < 100
    assert metadata["outputs"]["s2_post"]["valid_data_percent"] < 100
    assert metadata["processing"]["checkpoint_normalization"].startswith("not applied")
    assert metadata["model_input_validation"]["status"] == "mask_aware_ready"
    assert not metadata["model_input_validation"]["inference_compatible"]
    assert (output_dir / "preprocessing_manifest.json").is_file()
    assert (output_dir / "s2_post_valid_mask_4m.tif").is_file()


def test_force_full_preprocessing_keeps_all_scl_masked_scene_for_inference(tmp_path):
    manifest_path = _create_manifest(tmp_path)
    with rasterio.open(tmp_path / "s2_post_scl.tif", "r+") as scl:
        scl.write(np.full((27, 27), 3, dtype=np.uint8), 1)

    output_dir = tmp_path / "prepared_force_full"
    metadata = UnifiedPreprocessingEngine(allow_all_invalid=True).prepare_from_manifest(
        manifest_path,
        output_dir,
        project_root=tmp_path,
    )

    assert metadata["outputs"]["s2_post"]["valid_pixel_count"] == 0
    assert metadata["outputs"]["s2_post"]["invalid_or_nodata_pixel_count"] == metadata["outputs"]["s2_post"]["aoi_pixel_count"]
    assert not metadata["model_input_validation"]["inference_compatible"]
    with rasterio.open(output_dir / "s2_post_4m.tif") as prepared:
        assert not prepared.dataset_mask().any()


def test_rejects_source_band_order_mismatch_before_writing(tmp_path):
    manifest_path = _create_manifest(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["inputs"]["s2_pre"]["bands"] = list(reversed(S2_BANDS))
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    output_dir = tmp_path / "prepared"
    with pytest.raises(ValueError, match="manifest band order"):
        UnifiedPreprocessingEngine().prepare_from_manifest(manifest_path, output_dir, project_root=tmp_path)
    assert not output_dir.exists()


def test_rejects_acquisition_date_mismatch(tmp_path):
    manifest_path = _create_manifest(tmp_path)
    with rasterio.open(tmp_path / "s1_pre.tif", "r+") as dataset:
        dataset.update_tags(acquisition_date="2024-05-30")

    with pytest.raises(ValueError, match="source date mismatch"):
        UnifiedPreprocessingEngine().prepare_from_manifest(
            manifest_path,
            tmp_path / "prepared",
            project_root=tmp_path,
        )


def test_reprojects_sources_to_requested_projected_crs(tmp_path):
    manifest_path = _create_manifest(tmp_path)
    metadata = UnifiedPreprocessingEngine(target_crs="EPSG:32645").prepare_from_manifest(
        manifest_path,
        tmp_path / "prepared",
        project_root=tmp_path,
    )
    for role in ("s1_pre", "s1_post", "s2_pre", "s2_post"):
        with rasterio.open(tmp_path / metadata["outputs"][role]["path"]) as dataset:
            assert dataset.crs.to_string() == "EPSG:32645"
            assert dataset.width >= 128
            assert dataset.height >= 128


def test_masks_pixels_outside_geojson_aoi(tmp_path):
    manifest_path = _create_manifest(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    minx, miny, maxx, maxy = AOI_BOUNDS
    manifest["area"]["geometry"] = mapping(Polygon([(minx, miny), (maxx, miny), (maxx, maxy), (minx + 80, maxy), (minx, miny)]))
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    output_dir = tmp_path / "prepared"
    metadata = UnifiedPreprocessingEngine().prepare_from_manifest(
        manifest_path,
        output_dir,
        project_root=tmp_path,
    )

    for role in ("s1_pre", "s1_post", "s2_pre", "s2_post"):
        with rasterio.open(output_dir / f"{role}_4m.tif") as dataset:
            assert np.count_nonzero(dataset.dataset_mask()) < dataset.width * dataset.height
            assert metadata["outputs"][role]["aoi_pixel_count"] < dataset.width * dataset.height


def test_grid_padding_triggers_fallback_even_when_aoi_is_clear(tmp_path):
    manifest_path = _create_manifest(tmp_path)
    scl = json.loads(manifest_path.read_text())["inputs"]["s2_post"]["scl"]["asset_href"]
    with rasterio.open(scl, "r+") as ds:
        ds.write(np.full(ds.shape, 4, dtype="uint8"), 1)
    prepared = UnifiedPreprocessingEngine().prepare_from_manifest(
        manifest_path, tmp_path / "prepared", project_root=tmp_path,
    )
    request = DisasterRequest(
        location="synthetic", aoi=box(*AOI_BOUNDS), aoi_crs="EPSG:32646",
        pre_date_range=("2024-05-29", "2024-05-29"),
        post_date_range=("2024-07-16", "2024-07-16"),
        output_dir=tmp_path, force_full_predictions=True,
    )
    record = prepared["outputs"]["s1_pre"]
    with rasterio.open(tmp_path / "prepared" / "s1_pre_4m.tif", "r+") as ds:
        mask = ds.dataset_mask()
        mask[0, :] = 0
        ds.write_mask(mask)
    for output in prepared["outputs"].values():
        output["path"] = str(tmp_path / output["path"])
    assert record["invalid_or_nodata_pixel_count"] == 0
    ok, reason, _ = DisasterPipeline(request)._check_model_compatibility(prepared, tmp_path / "prepared")
    assert ok, reason
    assert record["grid_invalid_pixel_count"] >= mask.shape[1]


def test_disaster_pipeline_routes_verified_manifest_to_unified_engine(tmp_path):
    manifest_path = _create_manifest(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for record in manifest["inputs"].values():
        record["path"] = str(tmp_path / record["path"])
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    request = DisasterRequest(
        location="synthetic",
        pre_date_range=("2024-05-29", "2024-05-29"),
        post_date_range=("2024-07-16", "2024-07-16"),
        aoi=box(*AOI_BOUNDS),
        aoi_crs="EPSG:32646",
        output_dir=tmp_path / "assessment-output",
        force_full_predictions=False,
    )
    output_dir = tmp_path / "application_prepared"

    result = DisasterPipeline(request, workspace_root=tmp_path / "workspace").run(
        acquisition_manifest=manifest_path,
        prepared_output_dir=output_dir,
    )

    assert result["workflow"] == "disaster-assessment"
    assert result["status"] == "blocked"
    assert result["stages"]["acquisition"]["status"] == "reused"
    assert result["stages"]["preprocessing"]["status"] == "completed"
    assert result["stages"]["inference"]["status"] == "blocked"
    assert result["inference_executed"] is False
    assert (output_dir / "s1_pre_4m.tif").is_file()
    assert (output_dir / "preprocessing_manifest.json").is_file()
