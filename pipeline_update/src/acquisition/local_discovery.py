"""Local discovery of Sentinel acquisitions present on-disk."""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

try:
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.windows import Window, from_bounds
except ImportError:  # pragma: no cover - optional in lightweight test environments
    rasterio = None
    geometry_mask = None
    Window = None
    from_bounds = None

from pyproj import Transformer
from shapely.geometry import mapping
from shapely.ops import transform as transform_geometry

from src.constants import S1_BANDS, S2_BANDS


class LocalImageryDiscovery:
    """Scan local directories and assess candidates against a disaster request."""

    def __init__(self, search_roots: list[str | Path] | None = None) -> None:
        self.search_roots = [Path(root) for root in (search_roots or [])]

    def discover(self, search_roots: list[str | Path] | None = None) -> list[dict[str, Any]]:
        roots = [Path(root) for root in (search_roots or self.search_roots)]
        results: list[dict[str, Any]] = []
        for root in roots:
            if not root.exists():
                continue
            for path in sorted(root.rglob("*")):
                if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}:
                    results.append(self._inspect_geotiff(path))
        return results

    def discover_for_request(self, request: Any, *, include_safe: bool = True) -> dict[str, list[dict[str, Any]]]:
        roots = list(getattr(request, "local_data_dirs", ()) or self.search_roots)
        discovered = self.discover(search_roots=roots)
        candidates: dict[str, list[dict[str, Any]]] = {
            "s1_pre": [],
            "s1_post": [],
            "s2_pre": [],
            "s2_post": [],
            "safe": [],
        }
        for record in discovered:
            sensor = record.get("sensor")
            if sensor not in {"s1", "s2"}:
                continue
            acquisition_date = record.get("acquisition_date")
            date_roles = self._date_roles(request, acquisition_date)
            for period in date_roles:
                role = f"{sensor}_{period}"
                record_for_role = dict(record, role=role)
                self._assess_coverage(record_for_role, request)
                candidates[role].append(record_for_role)

            if acquisition_date is None:
                for period in ("pre", "post"):
                    role = f"{sensor}_{period}"
                    record_for_role = dict(record, role=role, unsuitable_reason="acquisition date is missing")
                    candidates[role].append(record_for_role)

        if not include_safe:
            candidates.pop("safe")
        return candidates

    @staticmethod
    def _date_roles(request: Any, value: str | None) -> list[str]:
        if not value:
            return []
        try:
            acquired = date.fromisoformat(value)
        except ValueError:
            return []
        roles = []
        for period, window in (("pre", request.pre_window), ("post", request.post_window)):
            if date.fromisoformat(window[0]) <= acquired <= date.fromisoformat(window[1]):
                roles.append(period)
        return roles

    @staticmethod
    def _sensor_from_name(name: str) -> str | None:
        upper = name.upper()
        if "S1" in upper or "SENTINEL-1" in upper:
            return "s1"
        if "S2" in upper or "SENTINEL-2" in upper:
            return "s2"
        return None

    def _inspect_geotiff(self, path: Path) -> dict[str, Any]:
        record: dict[str, Any] = {
            "kind": "geotiff",
            "product_type": "geotiff",
            "path": str(path),
            "sensor": self._sensor_from_name(path.name),
            "acquisition_date": self._extract_date(path.name),
            "bands": [],
            "suitable": False,
            "provenance": "local-discovery",
        }
        if rasterio is None:
            record["inspection_error"] = "rasterio is not installed"
            record["unsuitable_reason"] = "rasterio is required to inspect local GeoTIFFs"
            return record
        try:
            with rasterio.open(path) as dataset:
                bands = [dataset.descriptions[index] or f"band_{index + 1}" for index in range(dataset.count)]
                tags = dataset.tags()
                sensor = "s1" if bands == S1_BANDS else "s2" if bands == S2_BANDS else record["sensor"]
                acquisition_date = tags.get("acquisition_date") or self._extract_date(path.name)
                record.update(
                    {
                        "sensor": sensor,
                        "period": self._infer_period(path.name),
                        "acquisition_date": acquisition_date,
                        "bounds": list(dataset.bounds),
                        "crs": dataset.crs.to_string() if dataset.crs else None,
                        "width": dataset.width,
                        "height": dataset.height,
                        "bands": bands,
                        "metadata": {"tags": tags},
                        "relative_orbit": self._optional_int(tags.get("relative_orbit")),
                        "orbit_direction": tags.get("orbit_direction") or None,
                        "scene_ids": self._scene_ids(tags, sensor),
                        "scl_asset_href": tags.get("scl_asset_href") or None,
                        "resolution": [float(value) for value in dataset.res],
                        "nodata": dataset.nodata if dataset.nodata is None or np.isfinite(dataset.nodata) else str(dataset.nodata),
                        "acquisition_datetime_utc": tags.get("acquisition_datetime_utc") or None,
                    }
                )
                valid_count = 0
                finite_count = 0
                band_min = np.full(dataset.count, np.inf, dtype=np.float64)
                band_max = np.full(dataset.count, -np.inf, dtype=np.float64)
                for _, window in dataset.block_windows(1):
                    values = dataset.read(window=window)
                    valid_pixels = np.all(dataset.read_masks(window=window) > 0, axis=0)
                    finite_pixels = np.all(np.isfinite(values), axis=0)
                    usable = valid_pixels & finite_pixels
                    valid_count += int(usable.sum())
                    finite_count += int(finite_pixels.sum())
                    for band_index, band_values in enumerate(values):
                        if usable.any():
                            selected = band_values[usable]
                            band_min[band_index] = min(band_min[band_index], float(selected.min()))
                            band_max[band_index] = max(band_max[band_index], float(selected.max()))

                valid_fraction = float(valid_count / (dataset.width * dataset.height))
                band_std = [
                    float(upper - lower) if np.isfinite(lower) and np.isfinite(upper) else 0.0
                    for lower, upper in zip(band_min, band_max, strict=True)
                ]
                record.update(
                    {
                        "valid_pixel_fraction": valid_fraction,
                        "finite_pixel_count": finite_count,
                        "band_standard_deviations": band_std,
                        "inspection_error": None,
                    }
                )
                expected_bands = S1_BANDS if sensor == "s1" else S2_BANDS if sensor == "s2" else None
                reasons = []
                if expected_bands is None:
                    reasons.append("raster band descriptions do not identify a supported Sentinel input")
                elif bands != expected_bands:
                    reasons.append(f"band order mismatch: expected {expected_bands}, found {bands}")
                if dataset.crs is None:
                    reasons.append("raster CRS is missing")
                if not all(np.isfinite(value) and value > 0 for value in dataset.res):
                    reasons.append(f"raster resolution is invalid: {dataset.res}")
                if dataset.width <= 0 or dataset.height <= 0:
                    reasons.append("raster dimensions are invalid")
                if valid_count == 0:
                    reasons.append("raster contains no finite valid pixels")
                if any(value <= 0 for value in band_std):
                    reasons.append("one or more bands are empty or constant")
                if not acquisition_date:
                    reasons.append("acquisition date is missing")
                record["suitable"] = not reasons
                record["unsuitable_reason"] = "; ".join(reasons) if reasons else None
        except rasterio.errors.RasterioIOError as exc:
            record["inspection_error"] = str(exc)
            record["unsuitable_reason"] = f"raster cannot be opened: {exc}"
        return record

    @staticmethod
    def _scene_ids(tags: dict[str, str], sensor: str | None) -> list[str]:
        if sensor == "s1":
            raw = tags.get("scene_ids")
            if raw:
                try:
                    ids = json.loads(raw)
                    return ids if isinstance(ids, list) and all(isinstance(item, str) for item in ids) else []
                except json.JSONDecodeError:
                    return []
        scene_id = tags.get("scene_id") or tags.get("id_") or tags.get("system:index")
        return [scene_id] if scene_id else []

    @staticmethod
    def _optional_int(value: str | None) -> int | None:
        try:
            return int(value) if value else None
        except ValueError:
            return None

    @staticmethod
    def _assess_coverage(record: dict[str, Any], request: Any) -> None:
        if request.aoi_geometry is None or not record.get("crs") or not record.get("bounds"):
            record["aoi_covered"] = False
            record["unsuitable_reason"] = "; ".join(filter(None, [record.get("unsuitable_reason"), "AOI or raster CRS/bounds are unavailable"]))
            record["suitable"] = False
            return
        transform = Transformer.from_crs(request.aoi_crs, record["crs"], always_xy=True)
        aoi = transform_geometry(transform.transform, request.aoi_geometry)
        left, bottom, right, top = record["bounds"]
        aoi_left, aoi_bottom, aoi_right, aoi_top = aoi.bounds
        covered = left <= aoi_left and bottom <= aoi_bottom and right >= aoi_right and top >= aoi_top
        record["aoi_covered"] = covered
        record["aoi_coverage_percent"] = 100.0 if covered else 0.0
        if not covered:
            record["suitable"] = False
            record["unsuitable_reason"] = "; ".join(filter(None, [record.get("unsuitable_reason"), "raster bounds do not cover the complete AOI"]))
            return

        with rasterio.open(record["path"]) as dataset:
            requested = from_bounds(*aoi.bounds, transform=dataset.transform)
            col_start = max(0, int(np.floor(requested.col_off)))
            row_start = max(0, int(np.floor(requested.row_off)))
            col_stop = min(dataset.width, int(np.ceil(requested.col_off + requested.width)))
            row_stop = min(dataset.height, int(np.ceil(requested.row_off + requested.height)))
            window = Window(col_start, row_start, col_stop - col_start, row_stop - row_start)
            values = dataset.read(window=window)
            inside = geometry_mask(
                [mapping(aoi)],
                out_shape=(int(window.height), int(window.width)),
                transform=dataset.window_transform(window),
                invert=True,
            )
            valid = np.all(dataset.read_masks(window=window) > 0, axis=0) & np.all(np.isfinite(values), axis=0)
            aoi_pixel_count = int(inside.sum())
            valid_aoi_count = int((valid & inside).sum())
        valid_percent = 100.0 * valid_aoi_count / aoi_pixel_count if aoi_pixel_count else 0.0
        record["aoi_valid_data_percent"] = valid_percent
        record["aoi_valid_pixel_count"] = valid_aoi_count
        record["aoi_pixel_count"] = aoi_pixel_count
        if valid_aoi_count == 0:
            record["suitable"] = False
            record["unsuitable_reason"] = "; ".join(filter(None, [record.get("unsuitable_reason"), "AOI contains no finite valid source pixels"]))

    @staticmethod
    def _extract_date(name: str) -> str | None:
        match = re.search(r"(\d{4})[-_](\d{2})[-_](\d{2})", name)
        if match:
            return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
        match = re.search(r"(\d{8})", name)
        if match:
            return f"{match.group(1)[:4]}-{match.group(1)[4:6]}-{match.group(1)[6:8]}"
        return None

    @staticmethod
    def _infer_period(name: str) -> str | None:
        lowered = name.lower()
        if "pre" in lowered:
            return "pre"
        if "post" in lowered:
            return "post"
        return None
