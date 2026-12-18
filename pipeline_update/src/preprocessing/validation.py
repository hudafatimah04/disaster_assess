"""Validation helpers for disaster-oriented input preparation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

try:
    import rasterio
except ImportError:  # pragma: no cover - optional in lightweight test environments
    rasterio = None

from src.constants import S1_BANDS, S2_BANDS


def validate_raster(path: str | Path, *, expected_bands: int, expected_band_names: list[str] | None = None) -> dict[str, Any]:
    """Validate that a local raster is compatible with xBD-S12 inference inputs."""
    dataset = rasterio.open(path)
    try:
        if dataset.count != expected_bands:
            raise ValueError(f"{path} expected {expected_bands} bands, found {dataset.count}.")
        if expected_band_names is not None and list(dataset.descriptions) not in (expected_band_names, list(expected_band_names)):
            names = list(dataset.descriptions)
            if not names or set(names) != set(expected_band_names):
                raise ValueError(f"{path} band order does not match expected names: {expected_band_names}.")
        values = dataset.read()
        if not np.isfinite(values).all():
            raise ValueError(f"{path} contains non-finite values.")
        return {
            "path": str(path),
            "width": dataset.width,
            "height": dataset.height,
            "count": dataset.count,
            "crs": dataset.crs.to_string() if dataset.crs else None,
            "bounds": list(dataset.bounds),
            "valid_fraction": 1.0,
        }
    finally:
        dataset.close()


def validate_s1_raster(path: str | Path) -> dict[str, Any]:
    return validate_raster(path, expected_bands=2, expected_band_names=S1_BANDS)


def validate_s2_raster(path: str | Path) -> dict[str, Any]:
    return validate_raster(path, expected_bands=12, expected_band_names=S2_BANDS)


def validate_input_pair(paths: dict[str, str | Path]) -> dict[str, Any]:
    """Validate the four inference inputs are present and aligned."""
    required = ["s1_pre", "s1_post", "s2_pre", "s2_post"]
    missing = [key for key in required if key not in paths or not Path(paths[key]).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required input(s): {missing}")
    datasets: list[rasterio.DatasetReader] = []
    try:
        for key in required:
            datasets.append(rasterio.open(paths[key]))
        reference = datasets[0]
        for dataset in datasets[1:]:
            if dataset.width != reference.width or dataset.height != reference.height:
                raise ValueError("The four input rasters do not share the same dimensions.")
            if dataset.crs != reference.crs:
                raise ValueError("The four input rasters do not share the same CRS.")
            if not np.allclose(tuple(dataset.transform), tuple(reference.transform), rtol=0.0, atol=1e-8):
                raise ValueError("The four input rasters are not aligned on the same grid.")
        return {
            key: validate_raster(
                paths[key],
                expected_bands=2 if key.startswith("s1") else 12,
                expected_band_names=S1_BANDS if key.startswith("s1") else S2_BANDS,
            )
            for key in required
        }
    finally:
        for dataset in datasets:
            dataset.close()
