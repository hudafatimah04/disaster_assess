#!/usr/bin/env python3
"""Prepare one real, 128x128 Goalpara xBD-S12 inference chip."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.constants import S1_BANDS, S2_BANDS  # noqa: E402

DATA_DIR = ROOT / "data" / "inference" / "goalpara_assam_2024"
RAW_DIR = DATA_DIR / "raw"
PREPARED_DIR = DATA_DIR / "prepared"
COLLECTION_URL = "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items"
TARGET_SIZE = 128
TARGET_RESOLUTION_M = 4.0
S2_BAND_ASSETS = {
    "B1": "coastal",
    "B2": "blue",
    "B3": "green",
    "B4": "red",
    "B5": "rededge1",
    "B6": "rededge2",
    "B7": "rededge3",
    "B8": "nir",
    "B8A": "nir08",
    "B9": "nir09",
    "B11": "swir16",
    "B12": "swir22",
}
SCENES = {
    "s2_pre": {
        "id": "S2A_46RBP_20240525_0_L2A",
        "date": "2024-05-25",
    },
    "s2_post": {
        "id": "S2A_46RBP_20240714_0_L2A",
        "date": "2024-07-14",
    },
}
S1_SOURCES = {
    "s1_pre": {
        "path": RAW_DIR / "s1_2024-05-29_o114.tif",
        "date": "2024-05-29",
        "scene_id": "S1A_IW_GRDH_1SDV_20240529T120534_20240529T120559_054086_069394_110E",
    },
    "s1_post": {
        "path": RAW_DIR / "s1_2024-07-16_o114.tif",
        "date": "2024-07-16",
        "scene_id": "S1A_IW_GRDH_1SDV_20240716T120532_20240716T120557_054786_06ABD2_C71D",
    },
}


def _read_stac_item(scene_id: str) -> dict:
    request = Request(f"{COLLECTION_URL}/{scene_id}", headers={"Accept": "application/geo+json"})
    with urlopen(request, timeout=60) as response:
        item = json.load(response)
    if item.get("id") != scene_id:
        raise ValueError(f"STAC returned unexpected item for {scene_id}.")
    return item


def _save_raster(path: Path, data: np.ndarray, reference: rasterio.DatasetReader, transform: Affine, tags: dict) -> None:
    profile = reference.profile.copy()
    profile.update(
        driver="GTiff",
        width=data.shape[2],
        height=data.shape[1],
        count=data.shape[0],
        dtype="float32",
        transform=transform,
        nodata=None,
        compress="deflate",
        predictor=3,
    )
    with rasterio.open(path, "w", **profile) as output:
        output.write(data.astype(np.float32, copy=False))
        for index, name in enumerate(tags["bands"], start=1):
            output.set_band_description(index, name)
        output.update_tags(**{key: str(value) for key, value in tags.items() if key != "bands"})


def _validate_s1_sources() -> tuple[rasterio.DatasetReader, dict]:
    opened = {}
    metadata = {}
    reference_grid = None
    for role, source in S1_SOURCES.items():
        path = source["path"]
        if not path.is_file():
            raise FileNotFoundError(f"Required real Sentinel-1 source is missing: {path}")
        dataset = rasterio.open(path)
        opened[role] = dataset
        if dataset.count != len(S1_BANDS) or dataset.descriptions != tuple(S1_BANDS):
            raise ValueError(f"{role} must contain bands {S1_BANDS} in order: {path}")
        if not dataset.crs or not dataset.crs.is_projected:
            raise ValueError(f"{role} must have a projected CRS: {path}")
        grid = (dataset.width, dataset.height, dataset.crs, dataset.transform)
        if reference_grid is None:
            reference_grid = grid
        elif grid != reference_grid:
            raise ValueError("The two Sentinel-1 scenes do not share an identical grid.")
        values = dataset.read()
        if not np.isfinite(values).all():
            raise ValueError(f"{role} contains non-finite pixel values: {path}")
        if dataset.tags().get("id_") != source["scene_id"]:
            raise ValueError(f"{role} scene ID does not match the recorded Sentinel-1 product.")
        metadata[role] = {
            "acquisition_date": source["date"],
            "scene_id": source["scene_id"],
            "product": "COPERNICUS/S1_GRD",
            "relative_orbit": 114,
            "orbit_direction": "ASCENDING",
            "bands": S1_BANDS,
            "source_path": str(path.relative_to(ROOT)),
        }
    return opened["s1_pre"], {"datasets": opened, "sources": metadata}


def _target_scl_counts(item: dict, bounds: tuple[float, float, float, float]) -> dict[str, int]:
    with rasterio.open(item["assets"]["scl"]["href"]) as scl:
        window = from_bounds(*bounds, transform=scl.transform).round_offsets().round_lengths()
        values = scl.read(1, window=window, boundless=True)
    if values.size == 0:
        raise ValueError(f"No Sentinel-2 scene classification pixels cover {item['id']}.")
    return {str(key): int(value) for key, value in sorted(Counter(values.ravel().tolist()).items())}


def _read_s2_at_10m(item: dict, reference: rasterio.DatasetReader) -> np.ndarray:
    missing_assets = set(S2_BAND_ASSETS.values()) - set(item.get("assets", {}))
    if missing_assets:
        raise ValueError(f"{item['id']} is missing Sentinel-2 band assets: {sorted(missing_assets)}")

    output = np.empty((len(S2_BANDS), reference.height, reference.width), dtype=np.float32)
    for index, band in enumerate(S2_BANDS):
        asset = S2_BAND_ASSETS[band]
        with rasterio.open(item["assets"][asset]["href"]) as source:
            reproject(
                source=rasterio.band(source, 1),
                destination=output[index],
                src_transform=source.transform,
                src_crs=source.crs,
                src_nodata=source.nodata,
                dst_transform=reference.transform,
                dst_crs=reference.crs,
                dst_nodata=0,
                resampling=Resampling.bilinear,
            )
        if not np.isfinite(output[index]).all() or np.any(output[index] <= 0):
            raise ValueError(f"{item['id']} band {band} has missing or invalid values over the test AOI.")
    return output


def _resample_to_model_grid(
    source: np.ndarray,
    source_transform: Affine,
    crs: rasterio.crs.CRS,
    target_transform: Affine,
) -> np.ndarray:
    destination = np.empty((source.shape[0], TARGET_SIZE, TARGET_SIZE), dtype=np.float32)
    for index in range(source.shape[0]):
        reproject(
            source=source[index],
            destination=destination[index],
            src_transform=source_transform,
            src_crs=crs,
            dst_transform=target_transform,
            dst_crs=crs,
            resampling=Resampling.lanczos,
        )
    if not np.isfinite(destination).all():
        raise ValueError("Resampling produced non-finite values.")
    return destination


def main() -> None:
    PREPARED_DIR.mkdir(parents=True, exist_ok=True)
    output_paths = {
        "s1_pre": PREPARED_DIR / "s1_pre_4m.tif",
        "s1_post": PREPARED_DIR / "s1_post_4m.tif",
        "s2_pre": PREPARED_DIR / "s2_pre_4m.tif",
        "s2_post": PREPARED_DIR / "s2_post_4m.tif",
    }
    metadata_path = PREPARED_DIR / "acquisition_metadata.json"
    collisions = [path for path in [*output_paths.values(), metadata_path] if path.exists()]
    if collisions:
        raise FileExistsError(f"Refusing to overwrite existing prepared file(s): {collisions}")

    reference, s1_info = _validate_s1_sources()
    s1_datasets = s1_info["datasets"]
    try:
        resolution_x = abs(reference.transform.a)
        resolution_y = abs(reference.transform.e)
        if not np.isclose(resolution_x, 10.0) or not np.isclose(resolution_y, 10.0):
            raise ValueError(f"Expected 10m Sentinel-1 sources; found {resolution_x}m x {resolution_y}m.")
        if (
            reference.width * resolution_x < TARGET_SIZE * TARGET_RESOLUTION_M
            or reference.height * resolution_y < TARGET_SIZE * TARGET_RESOLUTION_M
        ):
            raise ValueError("The local Sentinel-1 footprint is too small for one 128x128 model chip.")

        target_transform = Affine(
            TARGET_RESOLUTION_M,
            0.0,
            reference.transform.c,
            0.0,
            -TARGET_RESOLUTION_M,
            reference.transform.f,
        )
        target_bounds = (
            target_transform.c,
            target_transform.f - TARGET_SIZE * TARGET_RESOLUTION_M,
            target_transform.c + TARGET_SIZE * TARGET_RESOLUTION_M,
            target_transform.f,
        )

        provenance = {
            "disaster": "Goalpara, Assam, India floods (July 2024)",
            "area": {
                "crs": reference.crs.to_string(),
                "bounds": list(target_bounds),
                "width_m": TARGET_SIZE * TARGET_RESOLUTION_M,
                "height_m": TARGET_SIZE * TARGET_RESOLUTION_M,
                "note": "One 128x128 chip (512m square), NW-anchored to the existing 520m Sentinel-1 footprint.",
            },
            "sources": dict(s1_info["sources"]),
            "preprocessing": {
                "sentinel1_input_units": "Google Earth Engine COPERNICUS/S1_GRD VV/VH in dB",
                "sentinel2_input_units": "Sentinel-2 L2A COG reflectance stored as original integer reflectance values; no scale factor applied",
                "sentinel2_band_order": S2_BANDS,
                "s2_stac_collection": "sentinel-2-l2a",
                "s2_band_resampling_to_10m": "bilinear",
                "all_inputs_resampling_to_4m": "lanczos",
                "grid": "All four sources prepared to a shared 128x128 EPSG:32646 grid at 4m.",
                "cloud_handling": (
                    "No cloud masking, radiometric correction, or value replacement applied. "
                    "Sentinel-2 SCL counts are recorded per scene."
                ),
            },
        }

        for role, scene_info in SCENES.items():
            item = _read_stac_item(scene_info["id"])
            properties = item["properties"]
            if properties.get("datetime", "").startswith(scene_info["date"]) is False:
                raise ValueError(f"Acquisition date mismatch for {item['id']}: {properties.get('datetime')}")
            if properties.get("proj:epsg") != 32646:
                raise ValueError(f"{item['id']} is not in the expected UTM zone 46N.")
            if properties.get("mgrs:grid_square") != "BP" or properties.get("mgrs:utm_zone") != 46:
                raise ValueError(f"{item['id']} does not cover expected MGRS tile 46RBP.")

            s2_10m = _read_s2_at_10m(item, reference)
            prepared = _resample_to_model_grid(s2_10m, reference.transform, reference.crs, target_transform)
            if role in output_paths:
                _save_raster(
                    output_paths[role],
                    prepared,
                    reference,
                    target_transform,
                    {"bands": S2_BANDS, "scene_id": item["id"], "acquisition_date": scene_info["date"]},
                )
            provenance["sources"][role] = {
                "acquisition_date": scene_info["date"],
                "scene_id": item["id"],
                "product_id": item["id"],
                "tile_id": "46RBP",
                "collection": "sentinel-2-l2a",
                "tile_cloud_cover_percent": properties.get("eo:cloud_cover"),
                "scl_class_counts_over_source_footprint": _target_scl_counts(item, reference.bounds),
                "bands": S2_BANDS,
            }

        for role, dataset in s1_datasets.items():
            values = dataset.read().astype(np.float32)
            prepared = _resample_to_model_grid(values, dataset.transform, dataset.crs, target_transform)
            _save_raster(
                output_paths[role],
                prepared,
                dataset,
                target_transform,
                {
                    "bands": S1_BANDS,
                    "scene_id": S1_SOURCES[role]["scene_id"],
                    "acquisition_date": S1_SOURCES[role]["date"],
                    "relative_orbit": 114,
                    "orbit_direction": "ASCENDING",
                },
            )

        for role, path in output_paths.items():
            with rasterio.open(path) as dataset:
                if (dataset.width, dataset.height) != (TARGET_SIZE, TARGET_SIZE):
                    raise ValueError(f"{role} output is not exactly 128x128.")
                if dataset.crs != reference.crs or dataset.transform != target_transform:
                    raise ValueError(f"{role} output does not match the common target grid.")
                if not np.isfinite(dataset.read()).all():
                    raise ValueError(f"{role} output contains non-finite pixels.")

        provenance["sources"]["s1_pre"]["prepared_path"] = str(output_paths["s1_pre"].relative_to(ROOT))
        provenance["sources"]["s1_post"]["prepared_path"] = str(output_paths["s1_post"].relative_to(ROOT))
        provenance["sources"]["s2_pre"]["prepared_path"] = str(output_paths["s2_pre"].relative_to(ROOT))
        provenance["sources"]["s2_post"]["prepared_path"] = str(output_paths["s2_post"].relative_to(ROOT))
        metadata_path.write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for role, path in output_paths.items():
            print(f"{role}: {path.relative_to(ROOT)}")
        print(f"Metadata: {metadata_path.relative_to(ROOT)}")
    finally:
        for dataset in s1_datasets.values():
            dataset.close()


if __name__ == "__main__":
    main()
