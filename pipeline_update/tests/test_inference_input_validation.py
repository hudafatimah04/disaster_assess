from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine

from src.constants import S1_BANDS, S2_BANDS
from src.inference.from_file import SingleRasterDataset, validate_inference_inputs
from src.inference.from_hub import InferenceFromHub


def _write_raster(path, bands, *, invalid_pixel=False, all_invalid=False, descriptions=None):
    y, x = np.indices((128, 128), dtype=np.float32)
    values = np.stack([index * 100 + x + y for index in range(len(bands))]).astype(np.float32)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=128,
        height=128,
        count=len(bands),
        dtype="float32",
        crs="EPSG:32646",
        transform=Affine(4, 0, 262140, 0, -4, 2897870),
        nodata=np.nan,
    ) as output:
        output.write(values)
        for index, name in enumerate(descriptions or bands, start=1):
            output.set_band_description(index, name)
        if invalid_pixel:
            mask = np.full((128, 128), 255, dtype=np.uint8)
            mask[12, 19] = 0
            output.write_mask(mask)
        if all_invalid:
            output.write_mask(np.zeros((128, 128), dtype=np.uint8))


def _write_four_inputs(tmp_path, *, invalid_role=None, reordered_role=None):
    paths = {}
    for role, bands in (
        ("s1_pre", S1_BANDS),
        ("s1_post", S1_BANDS),
        ("s2_pre", S2_BANDS),
        ("s2_post", S2_BANDS),
    ):
        path = tmp_path / f"{role}.tif"
        descriptions = list(bands)
        if role == reordered_role:
            descriptions[0], descriptions[1] = descriptions[1], descriptions[0]
        _write_raster(
            path,
            bands,
            invalid_pixel=role == invalid_role,
            descriptions=descriptions,
        )
        paths[role] = path
    return paths


def test_valid_prepared_inputs_pass_preflight_and_torchgeo_loader(tmp_path):
    paths = _write_four_inputs(tmp_path)
    metadata = validate_inference_inputs(paths)

    assert set(metadata) == {"s1_pre", "s1_post", "s2_pre", "s2_post"}
    assert metadata["s2_post"]["resolution_meters"] == [4.0, 4.0]
    dataset = SingleRasterDataset(str(paths["s2_post"]), all_bands=S2_BANDS)
    sample = dataset[dataset.bounds]
    assert tuple(sample["image"].shape) == (12, 128, 128)
    assert np.isfinite(sample["image"].numpy()).all()


def test_preflight_rejects_masked_pixels_without_filling_them(tmp_path):
    paths = _write_four_inputs(tmp_path, invalid_role="s2_post")

    with pytest.raises(ValueError, match="1 masked/nodata pixels"):
        validate_inference_inputs(paths)


def test_preflight_allows_fully_masked_inputs_only_for_forced_fallback(tmp_path):
    paths = _write_four_inputs(tmp_path, invalid_role="s2_post")
    _write_raster(paths["s2_post"], S2_BANDS, all_invalid=True)

    metadata = validate_inference_inputs(
        paths,
        allow_masked_pixels=True,
        allow_all_masked_pixels=True,
    )

    assert metadata["s2_post"]["valid_pixel_count"] == 0
    assert metadata["s2_post"]["invalid_pixel_count"] == 128 * 128


def test_midpoint_imputation_fills_invalid_pixels_and_records_source_pixels(tmp_path):
    source_path = tmp_path / "s2_post.tif"
    _write_raster(source_path, S2_BANDS, invalid_pixel=True)
    inference = InferenceFromHub.__new__(InferenceFromHub)
    inference._stats = {
        "s2": {"1st": [0.0] * len(S2_BANDS), "99th": [10.0] * len(S2_BANDS)},
        "s1": {"1st": [0.0] * len(S1_BANDS), "99th": [10.0] * len(S1_BANDS)},
    }

    filled_path = inference._write_imputed_input(source_path, "s2_post", tmp_path)

    with rasterio.open(filled_path) as filled:
        assert filled.dataset_mask().all()
        assert np.all(filled.read()[:, 12, 19] == 5.0)
        assert filled.tags()["invalid_pixel_count"] == "1"
        assert "normalizes to 0.5" in filled.tags()["imputation_method"]


def test_force_full_inference_uses_temporary_filled_inputs_and_preserves_original_masks(tmp_path):
    paths = _write_four_inputs(tmp_path, invalid_role="s2_post")
    inference = InferenceFromHub.__new__(InferenceFromHub)
    inference._stats = {
        "s2": {"1st": [0.0] * len(S2_BANDS), "99th": [10.0] * len(S2_BANDS)},
        "s1": {"1st": [0.0] * len(S1_BANDS), "99th": [10.0] * len(S1_BANDS)},
    }
    captured = {}

    def run_with_filled_paths(filled_paths, **kwargs):
        captured["filled_path"] = Path(filled_paths["s2_post"])
        captured["validity_path"] = Path(kwargs["_validity_paths"]["s2_post"])
        captured["imputation"] = kwargs["_input_imputation"]
        with rasterio.open(filled_paths["s2_post"]) as filled:
            assert filled.dataset_mask().all()
            assert np.all(filled.read()[:, 12, 19] == 5.0)
        return {"input_imputation": kwargs["_input_imputation"]}

    inference._run_inference_for_roles = run_with_filled_paths
    result = inference.run_inference_for_roles(paths, force_full_predictions=True)

    assert result["input_imputation"]["s2_post"]["invalid_pixel_count"] == 1
    assert captured["validity_path"] == paths["s2_post"]
    assert not captured["filled_path"].exists()


def test_preflight_rejects_band_order_mismatch(tmp_path):
    paths = _write_four_inputs(tmp_path, reordered_role="s2_pre")

    with pytest.raises(ValueError, match="exact order"):
        validate_inference_inputs(paths)
