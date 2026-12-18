"""Unified xBD-S12 preprocessing and source-manifest validation."""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

try:
    import rasterio
    from affine import Affine
    from rasterio.enums import Resampling
    from rasterio.features import geometry_mask
    from rasterio.warp import reproject
    from rasterio.windows import Window, from_bounds
except ImportError:  # pragma: no cover - optional in lightweight test environments
    rasterio = None
    Affine = Any
    Resampling = None
    geometry_mask = None
    reproject = None
    Window = Any
    from_bounds = None

from pyproj import CRS as PyprojCRS
from pyproj import Transformer
from shapely.geometry import box, mapping, shape
from shapely.ops import transform as transform_geometry

from src.constants import S1_BANDS, S2_BANDS
from src.preprocessing.validation import validate_input_pair

ROLE_ORDER = ("s1_pre", "s1_post", "s2_pre", "s2_post")
SENSOR_MODE_ROLES = {
    "paired": ROLE_ORDER,
    "auto_best_available": ROLE_ORDER,
    "optical_pair": ("s2_pre", "s2_post"),
    "sar_pair": ("s1_pre", "s1_post"),
}
SCL_VALID_CLASSES = (2, 4, 5, 6)
SCL_INVALID_CLASSES = (0, 1, 3, 7, 8, 9, 10, 11)
SCL_CLASS_NAMES = {
    "0": "no data",
    "1": "saturated or defective",
    "2": "dark area pixels",
    "3": "cloud shadows",
    "4": "vegetation",
    "5": "bare soils",
    "6": "water",
    "7": "cloud low probability or unclassified",
    "8": "cloud medium probability",
    "9": "cloud high probability",
    "10": "thin cirrus",
    "11": "snow or ice",
}


def _manifest_roles(manifest: dict[str, Any]) -> tuple[str, ...]:
    sensor_mode = manifest.get("sensor_mode", "paired")
    inputs = manifest.get("inputs", {})
    if sensor_mode == "optical_pair":
        return ("s2_pre", "s2_post")
    if sensor_mode == "sar_pair":
        return ("s1_pre", "s1_post")
    if sensor_mode in {"paired", "auto_best_available"} and isinstance(inputs, dict):
        return ROLE_ORDER
    raise ValueError(f"Unsupported sensor_mode in acquisition manifest: {sensor_mode!r}")


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read acquisition manifest {path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"Acquisition manifest must contain a JSON object: {path}")
    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("Acquisition manifest is missing the 'inputs' object.")
    expected_roles = _manifest_roles(manifest)
    missing_roles = [role for role in expected_roles if role not in inputs]
    if missing_roles:
        raise ValueError(f"Acquisition manifest is missing required inputs: {missing_roles}")
    return manifest


def _resolve_source_path(path_value: Any, project_root: Path) -> Path:
    if not isinstance(path_value, str) or not path_value:
        raise ValueError("Each acquisition manifest input must provide a non-empty path.")
    path = Path(path_value)
    return path if path.is_absolute() else project_root / path


def _record_path(path: Path, project_root: Path) -> str:
    try:
        return str(path.relative_to(project_root))
    except ValueError:
        return str(path)


def _manifest_scene_ids(record: dict[str, Any]) -> list[str]:
    ids = record.get("scene_ids")
    if not isinstance(ids, list) or not ids or not all(isinstance(item, str) for item in ids):
        raise ValueError("Acquisition manifest input must include non-empty scene_ids.")
    return [item.rsplit("/", 1)[-1] for item in ids]


def _validate_source_raster(role: str, record: dict[str, Any], path: Path, aoi, aoi_crs) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required {role} source raster does not exist: {path}")
    expected_bands = S1_BANDS if role.startswith("s1") else S2_BANDS
    expected_scene_ids = _manifest_scene_ids(record)
    expected_date = record.get("acquisition_date")
    expected_order = record.get("bands")
    if expected_order != expected_bands:
        raise ValueError(f"{role} manifest band order must be {expected_bands}; found {expected_order}.")

    try:
        dataset = rasterio.open(path)
    except rasterio.errors.RasterioIOError as exc:
        raise ValueError(f"Unable to open {role} source raster {path}: {exc}") from exc
    with dataset:
        if dataset.count != len(expected_bands):
            raise ValueError(f"{role} source must have {len(expected_bands)} bands; found {dataset.count}: {path}")
        if list(dataset.descriptions) != expected_bands:
            raise ValueError(f"{role} source band order must be {expected_bands}; found {list(dataset.descriptions)}: {path}")
        if dataset.crs is None:
            raise ValueError(f"{role} source has no CRS: {path}")
        if dataset.crs != aoi_crs:
            from pyproj import Transformer
            from shapely.ops import transform as transform_geometry
            aoi = transform_geometry(Transformer.from_crs(aoi_crs, dataset.crs, always_xy=True).transform, aoi)
        aoi_bounds = aoi.bounds
        if not (
            dataset.bounds.left <= aoi_bounds[0]
            and dataset.bounds.bottom <= aoi_bounds[1]
            and dataset.bounds.right >= aoi_bounds[2]
            and dataset.bounds.top >= aoi_bounds[3]
        ):
            raise ValueError(f"{role} source bounds {dataset.bounds} do not cover AOI bounds {aoi_bounds}: {path}")

        tags = dataset.tags()
        if role.startswith("s1"):
            if "cdse" in str(tags.get("provider") or record.get("source")).lower():
                raise ValueError("Uncalibrated CDSE SAR cannot be used for model inference.")
            tagged_ids = tags.get("scene_ids")
            if tagged_ids:
                try:
                    actual_ids = json.loads(tagged_ids)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{role} source has malformed scene_ids metadata: {path}") from exc
            else:
                actual_ids = [tags.get("id_") or tags.get("system-index") or ""]
        else:
            actual_ids = [tags.get("scene_id") or ""]
        if not isinstance(actual_ids, list) or not all(isinstance(item, str) for item in actual_ids):
            raise ValueError(f"{role} source has invalid scene ID metadata: {path}")
        actual_ids = [item.rsplit("/", 1)[-1] for item in actual_ids if item]
        if actual_ids != expected_scene_ids:
            raise ValueError(f"{role} source scene ID mismatch: expected {expected_scene_ids}, found {actual_ids}.")
        if tags.get("acquisition_date") != expected_date:
            raise ValueError(f"{role} source date mismatch: expected {expected_date}, found {tags.get('acquisition_date')!r}.")

        dimensions = record.get("dimensions", {})
        if dimensions and (
            dimensions.get("width") != dataset.width or dimensions.get("height") != dataset.height or dimensions.get("count") != dataset.count
        ):
            raise ValueError(f"{role} source dimensions/count do not match the acquisition manifest.")
        expected_crs = record.get("crs")
        if expected_crs and rasterio.crs.CRS.from_string(expected_crs) != dataset.crs:
            raise ValueError(f"{role} source CRS {dataset.crs} does not match manifest CRS {expected_crs}.")

        values = dataset.read()
        source_valid = np.all(dataset.read_masks() > 0, axis=0) & np.all(np.isfinite(values), axis=0)
        if not source_valid.any():
            raise ValueError(f"{role} source contains no finite, valid pixels: {path}")
        band_stats = []
        for index, name in enumerate(expected_bands):
            band = values[index][source_valid]
            if band.size == 0 or float(np.std(band)) <= 0:
                raise ValueError(f"{role} source band {name} has no valid values or is constant: {path}")
            band_stats.append(
                {
                    "band": name,
                    "minimum": float(np.min(band)),
                    "maximum": float(np.max(band)),
                    "mean": float(np.mean(band)),
                    "standard_deviation": float(np.std(band)),
                }
            )
        return {
            "path": str(path),
            "scene_ids": expected_scene_ids,
            "acquisition_date": expected_date,
            "crs": dataset.crs.to_string(),
            "resolution": [float(value) for value in dataset.res],
            "dimensions": {"width": dataset.width, "height": dataset.height, "count": dataset.count},
            "bounds": [float(value) for value in dataset.bounds],
            "transform": list(dataset.transform),
            "nodata": dataset.nodata if dataset.nodata is None or np.isfinite(dataset.nodata) else str(dataset.nodata),
            "bands": expected_bands,
            "valid_source_pixel_fraction": float(source_valid.mean()),
            "finite_valid_values": bool(np.isfinite(values[:, source_valid]).all()),
            "per_band_statistics": band_stats,
            "relative_orbit": int(tags["relative_orbit"]) if tags.get("relative_orbit", "").isdigit() else None,
            "orbit_direction": tags.get("orbit_direction") or None,
            "source": tags.get("source") or tags.get("collection"),
        }


def _source_window_for_target(
    dataset: rasterio.DatasetReader,
    target_crs: rasterio.crs.CRS,
    target_transform: Affine,
    width: int,
    height: int,
) -> Window:
    bounds = rasterio.transform.array_bounds(height, width, target_transform)
    if dataset.crs != target_crs:
        from rasterio.warp import transform_bounds

        bounds = transform_bounds(target_crs, dataset.crs, *bounds, densify_pts=21)
    requested = from_bounds(*bounds, transform=dataset.transform)
    col_start = max(0, math.floor(requested.col_off) - 3)
    row_start = max(0, math.floor(requested.row_off) - 3)
    col_stop = min(dataset.width, math.ceil(requested.col_off + requested.width) + 3)
    row_stop = min(dataset.height, math.ceil(requested.row_off + requested.height) + 3)
    window = Window(col_start, row_start, col_stop - col_start, row_stop - row_start)
    if window.width <= 0 or window.height <= 0:
        raise ValueError(f"Source raster does not cover target grid bounds {bounds}.")
    return window


def _write_mask(path: Path, values: np.ndarray, *, crs: rasterio.crs.CRS, transform: Affine, tags: dict[str, str]) -> None:
    profile = {
        "driver": "GTiff",
        "width": values.shape[1],
        "height": values.shape[0],
        "count": 1,
        "dtype": "uint8",
        "crs": crs,
        "transform": transform,
        "nodata": 0,
        "compress": "deflate",
    }
    with rasterio.open(path, "w", **profile) as output:
        output.write(values.astype(np.uint8, copy=False), 1)
        output.set_band_description(1, "valid" if "valid" in path.name else "SCL class")
        output.update_tags(**tags)


def _scl_to_target(
    href: str,
    *,
    aoi: Any,
    target_crs: rasterio.crs.CRS,
    target_transform: Affine,
    width: int,
    height: int,
) -> tuple[np.ndarray, dict[str, int]]:
    from src.acquisition.providers.cdse_nrt import asset_environment
    with asset_environment(href), rasterio.open(href) as source:
        if source.crs is None:
            raise ValueError(f"Sentinel-2 SCL asset has no CRS: {href}")
        window = _source_window_for_target(source, target_crs, target_transform, width, height)
        source_values = source.read(1, window=window)
        source_aoi = aoi
        if source.crs != target_crs:
            from pyproj import Transformer
            from shapely.ops import transform as transform_geometry

            backward = Transformer.from_crs(target_crs, source.crs, always_xy=True)
            source_aoi = transform_geometry(backward.transform, aoi)
        source_inside = geometry_mask(
            [mapping(source_aoi)],
            out_shape=source_values.shape,
            transform=source.window_transform(window),
            invert=True,
        )
        source_classes, source_counts = np.unique(source_values[source_inside], return_counts=True)
        source_class_counts = {str(int(value)): int(count) for value, count in zip(source_classes, source_counts, strict=True)}
        destination = np.zeros((height, width), dtype=np.uint8)
        reproject(
            source=source_values,
            destination=destination,
            src_transform=source.window_transform(window),
            src_crs=source.crs,
            src_nodata=source.nodata,
            dst_transform=target_transform,
            dst_crs=target_crs,
            dst_nodata=0,
            resampling=Resampling.nearest,
        )
        return destination, source_class_counts


def _resample_raster(
    dataset: rasterio.DatasetReader,
    *,
    target_crs: rasterio.crs.CRS,
    target_transform: Affine,
    width: int,
    height: int,
    resampling: Resampling,
) -> tuple[np.ndarray, np.ndarray]:
    window = _source_window_for_target(dataset, target_crs, target_transform, width, height)
    source_values = dataset.read(window=window).astype(np.float32, copy=False)
    source_valid = np.all(dataset.read_masks(window=window) > 0, axis=0) & np.all(np.isfinite(source_values), axis=0)
    destination = np.full((dataset.count, height, width), np.nan, dtype=np.float32)
    for band_index in range(dataset.count):
        reproject(
            source=source_values[band_index],
            destination=destination[band_index],
            src_transform=dataset.window_transform(window),
            src_crs=dataset.crs,
            src_nodata=dataset.nodatavals[band_index],
            dst_transform=target_transform,
            dst_crs=target_crs,
            dst_nodata=np.nan,
            resampling=resampling,
        )

    valid_destination = np.zeros((height, width), dtype=np.uint8)
    reproject(
        source=source_valid.astype(np.uint8),
        destination=valid_destination,
        src_transform=dataset.window_transform(window),
        src_crs=dataset.crs,
        src_nodata=0,
        dst_transform=target_transform,
        dst_crs=target_crs,
        dst_nodata=0,
        resampling=Resampling.nearest,
    )
    valid = (valid_destination == 1) & np.all(np.isfinite(destination), axis=0)
    return destination, valid


def _write_prepared_raster(
    path: Path,
    data: np.ndarray,
    valid: np.ndarray,
    *,
    bands: list[str],
    crs: rasterio.crs.CRS,
    transform: Affine,
    tags: dict[str, str],
) -> None:
    output_data = data.copy()
    output_data[:, ~valid] = np.nan
    profile = {
        "driver": "GTiff",
        "width": output_data.shape[2],
        "height": output_data.shape[1],
        "count": output_data.shape[0],
        "dtype": "float32",
        "crs": crs,
        "transform": transform,
        "nodata": np.nan,
        "compress": "deflate",
        "predictor": 3,
    }
    with rasterio.open(path, "w", **profile) as output:
        output.write(output_data)
        output.write_mask(valid.astype(np.uint8) * 255)
        for index, name in enumerate(bands, start=1):
            output.set_band_description(index, name)
        output.update_tags(**tags)


def _statistics(data: np.ndarray, valid: np.ndarray, bands: list[str]) -> list[dict[str, Any]]:
    reports = []
    for index, name in enumerate(bands):
        values = data[index][valid]
        if values.size == 0:
            reports.append({"band": name, "valid_pixel_count": 0, "constant": None})
            continue
        reports.append(
            {
                "band": name,
                "valid_pixel_count": int(values.size),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "mean": float(values.mean()),
                "standard_deviation": float(values.std()),
                "constant": bool(float(values.std()) == 0.0),
            }
        )
    return reports


class UnifiedPreprocessingEngine:
    """Validate acquisition provenance and prepare four aligned, masked xBD-S12 rasters."""

    def __init__(
        self,
        *,
        target_crs: str | None = None,
        target_resolution: float = 4.0,
        patch_size: int = 128,
        continuous_resampling: Any = None,
        allow_all_invalid: bool = False,
    ) -> None:
        self.target_crs = target_crs
        self.target_resolution = float(target_resolution)
        self.patch_size = int(patch_size)
        self.continuous_resampling = (
            continuous_resampling
            if continuous_resampling is not None
            else (Resampling.lanczos if Resampling is not None else None)
        )
        self.allow_all_invalid = bool(allow_all_invalid)

    def prepare_from_manifest(
        self,
        manifest_path: str | Path,
        output_dir: str | Path,
        *,
        project_root: str | Path | None = None,
    ) -> dict[str, Any]:
        """Create model-grid rasters and explicit validity masks from verified acquisitions."""
        if rasterio is None:
            raise RuntimeError("rasterio is required for unified raster preprocessing.")
        manifest_file = Path(manifest_path).resolve()
        project_dir = Path(project_root).resolve() if project_root is not None else Path.cwd().resolve()
        output_root = Path(output_dir)
        if not output_root.is_absolute():
            output_root = project_dir / output_root
        output_root = output_root.resolve()
        metadata_path = output_root / "preprocessing_manifest.json"

        manifest = _read_manifest(manifest_file)
        active_roles = _manifest_roles(manifest)
        sensor_mode = manifest.get("sensor_mode", "paired")
        expected_outputs = [
            metadata_path,
            *(output_root / f"{role}_4m.tif" for role in active_roles),
            *(output_root / f"{role}_valid_mask_4m.tif" for role in active_roles),
            *(output_root / f"{role}_scl_4m.tif" for role in active_roles if role.startswith("s2")),
        ]
        collisions = [path for path in expected_outputs if path.exists()]
        if collisions:
            raise FileExistsError(f"Refusing to overwrite existing preprocessing outputs: {collisions}")
        area = manifest.get("area")
        if not isinstance(area, dict):
            raise ValueError("Acquisition manifest is missing the reference 'area'.")
        bounds = area.get("bounds")
        if not isinstance(bounds, list | tuple) or len(bounds) != 4:
            raise ValueError(f"Acquisition manifest AOI bounds must contain four coordinates; found {bounds}.")
        source_bounds = tuple(float(value) for value in bounds)
        source_crs = rasterio.crs.CRS.from_user_input(area.get("crs"))
        source_aoi = shape(area["geometry"]) if area.get("geometry") else box(*source_bounds)
        if source_aoi.is_empty or not source_aoi.is_valid:
            raise ValueError("Acquisition manifest AOI geometry must be non-empty and valid.")
        geometry_bounds = source_aoi.bounds
        if not (
            source_bounds[0] <= geometry_bounds[0]
            and source_bounds[1] <= geometry_bounds[1]
            and source_bounds[2] >= geometry_bounds[2]
            and source_bounds[3] >= geometry_bounds[3]
        ):
            raise ValueError("Acquisition manifest AOI bounds do not contain the provided AOI geometry.")
        if self.target_crs:
            target_crs = rasterio.crs.CRS.from_user_input(self.target_crs)
        elif source_crs.is_projected:
            target_crs = source_crs
        else:
            from pyproj import Transformer
            from shapely.ops import transform as transform_geometry

            to_geographic = Transformer.from_crs(source_crs, "EPSG:4326", always_xy=True)
            center = transform_geometry(to_geographic.transform, source_aoi).centroid
            longitude, latitude = center.x, center.y
            if not (-180 <= longitude <= 180 and -80 <= latitude <= 84):
                raise ValueError("AOI is outside the supported UTM latitude range; provide an explicit projected target CRS.")
            zone = min(60, max(1, int((longitude + 180) // 6) + 1))
            target_crs = rasterio.crs.CRS.from_epsg((32600 if latitude >= 0 else 32700) + zone)
        if not target_crs.is_projected:
            raise ValueError(f"Target CRS must be projected for metric-resolution processing; found {target_crs}.")
        from pyproj import CRS as PyprojCRS

        target_axis_info = PyprojCRS.from_user_input(target_crs).axis_info
        if not target_axis_info or not target_axis_info[0].unit_conversion_factor:
            raise ValueError(f"Target CRS has no usable linear unit conversion: {target_crs}.")
        unit_to_meters = target_axis_info[0].unit_conversion_factor
        if not math.isfinite(unit_to_meters) or unit_to_meters <= 0:
            raise ValueError(f"Target CRS has an invalid linear unit conversion: {target_crs}.")
        grid_resolution = self.target_resolution / unit_to_meters
        if target_crs != source_crs:
            from pyproj import Transformer
            from shapely.ops import transform as transform_geometry

            forward = Transformer.from_crs(source_crs, target_crs, always_xy=True)
            aoi = transform_geometry(forward.transform, source_aoi)
        else:
            aoi = source_aoi

        minx, miny, maxx, maxy = aoi.bounds
        aoi_target_bounds = [minx, miny, maxx, maxy]
        width_float = (maxx - minx) / grid_resolution
        height_float = (maxy - miny) / grid_resolution
        width = math.ceil(width_float - 1e-8)
        height = math.ceil(height_float - 1e-8)
        if width < self.patch_size or height < self.patch_size:
            raise ValueError(
                f"AOI produces a {width}x{height} target grid at {self.target_resolution:g}m; "
                f"the pretrained workflow requires at least {self.patch_size}x{self.patch_size} pixels."
            )

        target_transform = Affine(grid_resolution, 0.0, minx, 0.0, -grid_resolution, maxy)
        aoi_pixels = geometry_mask([mapping(aoi)], out_shape=(height, width), transform=target_transform, invert=True)
        if not aoi_pixels.any():
            raise ValueError("No target-grid pixels fall within the requested AOI.")
        target_bounds = list(rasterio.transform.array_bounds(height, width, target_transform))

        inputs = manifest["inputs"]
        source_metadata: dict[str, dict[str, Any]] = {}
        source_paths: dict[str, Path] = {}
        for role in active_roles:
            record = inputs[role]
            source_path = _resolve_source_path(record.get("path"), project_dir)
            source_metadata[role] = _validate_source_raster(role, record, source_path, source_aoi, source_crs)
            source_paths[role] = source_path

        has_s2 = any(role.startswith("s2") for role in active_roles)
        if has_s2:
            scl_policy = manifest.get("scl_policy") or {}
            manifest_invalid = tuple(scl_policy.get("mask_classes", []))
            if set(manifest_invalid) != set(SCL_INVALID_CLASSES) or set(scl_policy.get("retained_classes", [])) != set(SCL_VALID_CLASSES):
                raise ValueError("Acquisition manifest SCL policy does not match the required valid/invalid classes.")

        output_root.mkdir(parents=True, exist_ok=True)
        raster_records: dict[str, dict[str, Any]] = {}
        for role in active_roles:
            is_s2 = role.startswith("s2")
            bands = S2_BANDS if is_s2 else S1_BANDS
            output_path = output_root / f"{role}_4m.tif"
            mask_path = output_root / f"{role}_valid_mask_4m.tif"
            with rasterio.open(source_paths[role]) as source:
                data, source_valid = _resample_raster(
                    source,
                    target_crs=target_crs,
                    target_transform=target_transform,
                    width=width,
                    height=height,
                    resampling=self.continuous_resampling,
                )

            valid = source_valid & aoi_pixels
            scl_counts: dict[str, int] | None = None
            scl_source_counts: dict[str, int] | None = None
            scl_path: Path | None = None
            scl_valid_count: int | None = None
            scl_source_valid_percent: float | None = None
            scl_href: str | None = None
            if is_s2:
                scl_record = inputs[role].get("scl")
                if not isinstance(scl_record, dict):
                    raise ValueError(f"{role} acquisition manifest has no same-scene SCL asset.")
                expected_id = source_metadata[role]["scene_ids"][0]
                if scl_record.get("source_scene_id") != expected_id:
                    raise ValueError(f"{role} SCL asset scene ID does not match reflectance source {expected_id}.")
                scl_href = scl_record.get("asset_href")
                if not isinstance(scl_href, str) or not scl_href:
                    raise ValueError(f"{role} acquisition manifest has no SCL asset URL.")
                scl, scl_source_counts = _scl_to_target(
                    scl_href,
                    aoi=aoi,
                    target_crs=target_crs,
                    target_transform=target_transform,
                    width=width,
                    height=height,
                )
                classes, counts = np.unique(scl[aoi_pixels], return_counts=True)
                scl_counts = {str(int(value)): int(count) for value, count in zip(classes, counts, strict=True)}
                scl_valid_count = int(sum(scl_counts.get(str(value), 0) for value in SCL_VALID_CLASSES))
                native_scl_total = sum(scl_source_counts.values())
                native_scl_valid = sum(scl_source_counts.get(str(value), 0) for value in SCL_VALID_CLASSES)
                scl_source_valid_percent = round(100.0 * native_scl_valid / native_scl_total, 4) if native_scl_total else 0.0
                recorded_scl_counts = scl_record.get("class_counts")
                if recorded_scl_counts is not None and {str(key): int(value) for key, value in recorded_scl_counts.items()} != scl_source_counts:
                    raise ValueError(
                        f"{role} source SCL counts do not match the verified acquisition manifest: {scl_source_counts} != {recorded_scl_counts}."
                    )
                valid &= np.isin(scl, SCL_VALID_CLASSES)
                scl_path = output_root / f"{role}_scl_4m.tif"
                _write_mask(
                    scl_path,
                    scl,
                    crs=target_crs,
                    transform=target_transform,
                    tags={"scene_id": expected_id, "mask_source": "same-scene Sentinel-2 SCL", "resampling": "nearest"},
                )

            if not valid.any() and not self.allow_all_invalid:
                raise ValueError(f"{role} has no valid pixels after AOI, source nodata, and SCL masking.")
            if not np.isfinite(data[:, valid]).all():
                raise ValueError(f"{role} contains non-finite pixel values inside its valid-data mask.")
            stats = _statistics(data, valid, bands)
            constant_bands = [item["band"] for item in stats if item.get("constant")]
            if constant_bands:
                raise ValueError(f"{role} contains unexpected constant output band(s): {constant_bands}.")
            scene_id = source_metadata[role]["scene_ids"][0]
            tags = {
                "role": role,
                "scene_id": scene_id,
                "acquisition_date": source_metadata[role]["acquisition_date"],
                "source_path": str(source_paths[role]),
                "resampling": self.continuous_resampling.name,
                "checkpoint_normalization": "not applied; performed by InferenceFromHub.NormalizeSentinel",
                "nodata_policy": "invalid pixels are NaN with dataset mask; never replaced with zero",
            }
            _write_prepared_raster(
                output_path,
                data,
                valid,
                bands=bands,
                crs=target_crs,
                transform=target_transform,
                tags=tags,
            )
            _write_mask(
                mask_path,
                valid.astype(np.uint8),
                crs=target_crs,
                transform=target_transform,
                tags={"role": role, "scene_id": scene_id, "mask_meaning": "1=valid, 0=invalid or outside AOI"},
            )
            valid_count = int(valid.sum())
            total_count = int(aoi_pixels.sum())
            source_valid_count = int((source_valid & aoi_pixels).sum())
            raster_records[role] = {
                "path": _record_path(output_path, project_dir),
                "valid_mask_path": _record_path(mask_path, project_dir),
                "scl_path": _record_path(scl_path, project_dir) if scl_path else None,
                "scene_ids": source_metadata[role]["scene_ids"],
                "acquisition_date": source_metadata[role]["acquisition_date"],
                "source_path": _record_path(source_paths[role], project_dir),
                "source": inputs[role].get("source") or inputs[role].get("collection"),
                "source_provenance": {
                    "provider": source_metadata[role]["source"],
                    "relative_orbit": source_metadata[role]["relative_orbit"],
                    "orbit_direction": source_metadata[role]["orbit_direction"],
                    "scl_asset_href": scl_href,
                },
                "source_grid": {
                    "crs": source_metadata[role]["crs"],
                    "resolution": source_metadata[role]["resolution"],
                    "bounds": source_metadata[role]["bounds"],
                    "transform": source_metadata[role]["transform"],
                    "dimensions": source_metadata[role]["dimensions"],
                },
                "output_grid": {
                    "crs": target_crs.to_string(),
                    "resolution": [self.target_resolution, self.target_resolution],
                    "bounds": target_bounds,
                    "transform": list(target_transform),
                    "dimensions": {"width": width, "height": height, "count": len(bands)},
                    "dtype": "float32",
                    "bands": bands,
                },
                "resampling": self.continuous_resampling.name,
                "nodata": "NaN; explicitly represented by the GeoTIFF nodata value and dataset validity mask",
                "valid_pixel_count": valid_count,
                "aoi_pixel_count": total_count,
                "valid_data_percent": round(100.0 * valid_count / total_count, 4),
                "source_valid_data_percent": round(100.0 * source_valid_count / total_count, 4),
                "source_nodata_pixel_count": total_count - source_valid_count,
                "invalid_or_nodata_pixel_count": total_count - valid_count,
                "finite_valid_values": bool(np.isfinite(data[:, valid]).all()),
                "per_band_statistics_over_valid_pixels": stats,
                "scl_class_counts_on_target_grid": scl_counts,
                "scl_class_counts_on_native_grid": scl_source_counts,
                "scl_aoi_pixel_count_on_native_grid": (sum(scl_source_counts.values()) if scl_source_counts is not None else None),
                "scl_valid_data_percent_on_native_grid": scl_source_valid_percent,
                "scl_valid_pixel_count_on_target_grid": scl_valid_count,
                "scl_valid_data_percent_on_target_grid": (round(100.0 * scl_valid_count / total_count, 4) if scl_valid_count is not None else None),
                "scl_invalid_pixel_count_on_target_grid": (total_count - scl_valid_count if scl_valid_count is not None else None),
            }

        # Re-open all created rasters and verify the shared grid, band names, masks, and values.
        reference_grid: tuple[Any, ...] | None = None
        model_grid_valid = True
        patch_size_ok = True
        combined_valid: np.ndarray | None = None
        role_valid_percentages: dict[str, float] = {}
        model_grid_errors: list[str] = []
        for role in active_roles:
            output_path = project_dir / raster_records[role]["path"]
            expected_bands = S1_BANDS if role.startswith("s1") else S2_BANDS
            with rasterio.open(output_path) as dataset:
                grid = (dataset.width, dataset.height, dataset.crs, dataset.transform)
                if reference_grid is None:
                    reference_grid = grid
                elif (
                    (dataset.width, dataset.height) != reference_grid[:2]
                    or dataset.crs != reference_grid[2]
                    or not np.allclose(tuple(dataset.transform), tuple(reference_grid[3]), rtol=0.0, atol=1e-8)
                ):
                    raise ValueError(f"{role} output does not match the common target grid.")
                if list(dataset.descriptions) != expected_bands or dataset.count != len(expected_bands):
                    raise ValueError(f"{role} output band order/count is invalid: {dataset.descriptions}")
                values = dataset.read()
                valid = dataset.dataset_mask() > 0
                combined_valid = valid if combined_valid is None else (combined_valid & valid)
                role_valid_percentages[role] = round(100.0 * float(valid.sum()) / float(valid.size), 4) if valid.size else 0.0
                if not np.isfinite(values[:, valid]).all():
                    raise ValueError(f"{role} contains non-finite values in valid pixels.")
                if not valid.all():
                    model_grid_valid = False
                    model_grid_errors.append(f"{role} contains {int((~valid).sum())} invalid pixels on the model grid.")
                if dataset.width < self.patch_size or dataset.height < self.patch_size:
                    model_grid_valid = False
                    patch_size_ok = False
                    model_grid_errors.append(f"{role} is smaller than the {self.patch_size}x{self.patch_size} model patch.")

        overall_valid_percent = (
            round(100.0 * float(combined_valid.sum()) / float(combined_valid.size), 4)
            if combined_valid is not None and combined_valid.size
            else 0.0
        )
        mask_aware_compatible = bool(patch_size_ok and overall_valid_percent > 0.0)
        is_paired = set(active_roles) == set(ROLE_ORDER)
        inference_compatible = model_grid_valid and is_paired
        if not is_paired:
            block_reason = (
                f"No validated single-sensor model is registered for sensor_mode={sensor_mode!r}; "
                "only the four-input xBD-S12 fusion model is currently validated."
            )
            model_grid_errors.append(block_reason)
        elif not model_grid_valid:
            block_reason = (
                "Strict inference rejects nodata/masked pixels unless mask-aware mode is enabled "
                "(allow_masked_pixels=True stamps invalid pixels to class 99)."
            )
        else:
            block_reason = None

        metadata = {
            "reference": manifest.get("reference"),
            "created_at": datetime.now().astimezone().isoformat(),
            "source_manifest": str(manifest_file),
            "sensor_mode": sensor_mode,
            "requested_sensor_mode": manifest.get("requested_sensor_mode", sensor_mode),
            "degraded_from": manifest.get("degraded_from"),
            "degradation_reason": manifest.get("degradation_reason"),
            "active_roles": list(active_roles),
            "area": {
                "source_crs": source_crs.to_string(),
                "source_bounds": list(source_bounds),
                "crs": target_crs.to_string(),
                "bounds": aoi_target_bounds,
                "grid_bounds": target_bounds,
                "geometry_type": source_aoi.geom_type,
                "width_m": (maxx - minx) * unit_to_meters,
                "height_m": (maxy - miny) * unit_to_meters,
                "crs_unit_to_meters": unit_to_meters,
                "target_resolution_m": self.target_resolution,
                "grid_transform": list(target_transform),
                "dimensions": {"width": width, "height": height},
                "note": "Upsampling 10m source imagery to 4m aligns the model grid but does not add native spatial detail.",
            },
            "inputs": source_metadata,
            "outputs": raster_records,
            "processing": {
                "continuous_resampling": self.continuous_resampling.name,
                "categorical_scl_resampling": Resampling.nearest.name,
                "s1_value_interpretation": ("GEE COPERNICUS/S1_GRD VV/VH values preserved; no additional logarithmic conversion."),
                "s2_value_interpretation": (
                    "Earth Search Sentinel-2 L2A integer reflectance values preserved as float32; no arbitrary scale factor applied."
                ),
                "checkpoint_normalization": (
                    "not applied here; InferenceFromHub.NormalizeSentinel applies checkpoint 1st/99th percentile normalization."
                ),
                "aoi_clipping": "All output grids are defined by the exact reference AOI; pixels outside AOI are invalid.",
                "nodata": (
                    "Source nodata/non-finite values and invalid SCL pixels are retained as NaN "
                    "and represented in GeoTIFF dataset masks and separate validity rasters."
                ),
                "cloud_shadow_mask": (
                    {
                        "asset": "same-scene SCL href from acquisition manifest",
                        "resampling": "nearest",
                        "valid_classes": list(SCL_VALID_CLASSES),
                        "invalid_classes": list(SCL_INVALID_CLASSES),
                        "class_names": SCL_CLASS_NAMES,
                        "no_fill": True,
                    }
                    if has_s2
                    else None
                ),
            },
            "model_input_validation": {
                "passed": model_grid_valid,
                "status": "ready" if inference_compatible else ("mask_aware_ready" if mask_aware_compatible else "blocked"),
                "checks": [
                    f"{len(active_roles)} matching grids",
                    "expected band counts and order",
                    "at least one full patch",
                    "finite valid values",
                    "validated model compatibility",
                ],
                "errors": model_grid_errors,
                "inference_compatible": inference_compatible,
                "mask_aware_compatible": mask_aware_compatible,
                "overall_valid_percent": overall_valid_percent,
                "role_valid_percentages": role_valid_percentages,
                "inference_block_reason": block_reason,
            },
        }
        metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return metadata


class PreprocessingPipeline:
    """Prepare or validate the four scene inputs required by xBD-S12 inference."""

    def __init__(self, request: Any | None = None, *, workspace_root: str | Path | None = None) -> None:
        self.request = request
        self.workspace_root = Path(workspace_root) if workspace_root is not None else Path.cwd() / "outputs" / "disaster_preprocessing"

    def prepare(self, decision: dict[str, Any]) -> dict[str, Any]:
        """Validate all required inputs and emit metadata for selected files."""
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        selected = {role: meta["path"] for role, meta in decision.get("roles", {}).items() if meta.get("path") is not None}
        validated = validate_input_pair(selected)
        metadata = {
            "workspace_root": str(self.workspace_root),
            "selected": selected,
            "validated": validated,
            "status": "ready",
        }
        metadata_path = self.workspace_root / "preprocessing_metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return metadata

    def prepare_from_manifest(
        self,
        manifest_path: str | Path,
        output_dir: str | Path | None = None,
        *,
        project_root: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run the unified engine for an already verified acquisition manifest."""
        manifest_path = Path(manifest_path).resolve()
        if self.request is not None:
            self._validate_manifest_request(manifest_path)
        target_crs = getattr(self.request, "crs", None)
        if target_crs and not rasterio.crs.CRS.from_user_input(target_crs).is_projected:
            target_crs = None
        engine = UnifiedPreprocessingEngine(
            target_crs=target_crs,
            allow_all_invalid=bool(getattr(self.request, "force_full_predictions", False)),
        )
        return engine.prepare_from_manifest(
            manifest_path,
            output_dir or self.workspace_root / "preprocessed",
            project_root=project_root,
        )

    def _validate_manifest_request(self, manifest_path: Path) -> None:
        manifest = _read_manifest(manifest_path)
        inputs = manifest["inputs"]
        active_roles = _manifest_roles(manifest)
        request_mode = getattr(self.request, "sensor_mode", "paired")
        if request_mode == "paired" and set(active_roles) != set(ROLE_ORDER):
            raise ValueError("Paired sensor_mode requires all four roles in the acquisition manifest.")
        if request_mode == "optical_pair" and set(active_roles) != {"s2_pre", "s2_post"}:
            raise ValueError("optical_pair sensor_mode requires s2_pre and s2_post in the acquisition manifest.")
        if request_mode == "sar_pair" and set(active_roles) != {"s1_pre", "s1_post"}:
            raise ValueError("sar_pair sensor_mode requires s1_pre and s1_post in the acquisition manifest.")

        missing_roles = [role for role in active_roles if role not in inputs]
        if missing_roles:
            raise ValueError(f"Acquisition manifest is missing request roles: {missing_roles}")
        from src.acquisition.event_time import eligible
        for role in active_roles:
            if not eligible(self.request, role, inputs[role]):
                raise ValueError(f"{role} capture time is missing or incompatible with the disaster time.")
            acquisition_date = inputs[role].get("acquisition_date")
            window = self.request.pre_window if role.endswith("pre") else self.request.post_window
            if role.startswith("s2") and inputs[role].get("extended_window"):
                start, end = map(date.fromisoformat, window)
                if role.endswith("pre"):
                    start -= timedelta(days=14)
                else:
                    end = min(date.today(), end + timedelta(days=14))
                window = (start.isoformat(), end.isoformat())
            if not isinstance(acquisition_date, str) or not window[0] <= acquisition_date <= window[1]:
                raise ValueError(f"{role} acquisition date {acquisition_date!r} is outside the request window {window}.")
            if role.startswith("s1") and self.request.relative_orbit is not None:
                orbit = inputs[role].get("relative_orbit")
                source_path = _resolve_source_path(inputs[role].get("path"), Path.cwd().resolve())
                if source_path.is_file() and rasterio is not None:
                    with rasterio.open(source_path) as source:
                        tags = source.tags()
                    if orbit is None:
                        orbit = tags.get("relative_orbit") or tags.get("relativeOrbitNumber_start")
                if orbit is None:
                    raise ValueError(f"{role} source does not provide relative-orbit provenance.")
                if int(orbit) != self.request.relative_orbit:
                    raise ValueError(f"{role} relative orbit {orbit} does not match request {self.request.relative_orbit}.")
            if role.startswith("s1") and self.request.orbit_direction:
                direction = inputs[role].get("orbit_direction")
                if direction is None:
                    source_path = _resolve_source_path(inputs[role].get("path"), Path.cwd().resolve())
                    if source_path.is_file() and rasterio is not None:
                        with rasterio.open(source_path) as source:
                            source_tags = source.tags()
                        direction = source_tags.get("orbit_direction") or source_tags.get("orbitProperties_pass")
                if direction != self.request.orbit_direction:
                    raise ValueError(f"{role} orbit direction {direction!r} does not match request {self.request.orbit_direction!r}.")

        if self.request.aoi_geometry is None:
            return
        area = manifest["area"]
        manifest_crs = PyprojCRS.from_user_input(area.get("crs"))
        manifest_geometry = shape(area["geometry"]) if area.get("geometry") else box(*area["bounds"])
        request_crs = PyprojCRS.from_user_input(self.request.aoi_crs)
        if request_crs != manifest_crs:
            transformer = Transformer.from_crs(request_crs, manifest_crs, always_xy=True)
            request_geometry = transform_geometry(transformer.transform, self.request.aoi_geometry)
        else:
            request_geometry = self.request.aoi_geometry
        if not manifest_geometry.equals(request_geometry):
            raise ValueError("Acquisition manifest AOI does not match the disaster request AOI.")

    def run(self, paths: dict[str, Any]) -> dict[str, Any]:
        """Run validation on a set of already chosen raster paths."""
        selected = {role: str(path) for role, path in paths.items()}
        return validate_input_pair(selected)
