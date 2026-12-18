"""Sentinel-2 STAC/COG discovery helpers."""

from __future__ import annotations

import math
from datetime import date as date_type, datetime, timezone

UTC = timezone.utc
from pathlib import Path
from typing import Any

import numpy as np
try:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.features import geometry_mask
    from rasterio.warp import reproject, transform_bounds
    from rasterio.windows import Window, from_bounds
except ImportError:  # pragma: no cover - optional in lightweight test environments
    rasterio = None
    Resampling = None
    geometry_mask = None
    reproject = None
    transform_bounds = None
    Window = None
    from_bounds = None
import requests
from pyproj import CRS, Transformer
from shapely.geometry import box, mapping, shape
from shapely.ops import transform as transform_geometry

STAC_URL = "https://earth-search.aws.element84.com/v1"
DEFAULT_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]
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


def _coerce_date(value: str | date_type | None) -> date_type:
    if value is None:
        return date_type.today()
    if isinstance(value, date_type):
        return value
    return date_type.fromisoformat(str(value))


def _coerce_geometry(aoi: Any, aoi_crs: str | CRS | None = None):
    if aoi is None:
        return None
    if hasattr(aoi, "geom_type"):
        geometry = aoi
    elif isinstance(aoi, dict):
        if "geometry" in aoi:
            geometry = shape(aoi["geometry"])
        elif "coordinates" in aoi:
            geometry = shape(aoi)
        elif "bbox" in aoi:
            geometry = box(*aoi["bbox"])
        else:
            raise ValueError("AOI must be a Shapely geometry, GeoJSON geometry, Feature, or bbox.")
    elif isinstance(aoi, (list, tuple)) and len(aoi) == 4:
        geometry = box(*aoi)
    else:
        raise ValueError("AOI must be a Shapely geometry, GeoJSON geometry, Feature, or bbox.")

    source_crs = CRS.from_user_input(aoi_crs or "EPSG:4326")
    target_crs = CRS.from_epsg(4326)
    if source_crs != target_crs:
        transformer = Transformer.from_crs(source_crs, target_crs, always_xy=True)
        geometry = transform_geometry(transformer.transform, geometry)
    if geometry.is_empty or not geometry.is_valid:
        raise ValueError("AOI geometry must be non-empty and valid.")
    return geometry


def _bbox_from_aoi(aoi: Any, aoi_crs: str | CRS | None = None) -> list[float] | None:
    geometry = _coerce_geometry(aoi, aoi_crs)
    return [float(value) for value in geometry.bounds] if geometry is not None else None


def _normalize_band_name(name: str) -> str:
    normalized = name.upper()
    if normalized.startswith("B") and normalized[1:].isdigit():
        normalized = f"B{int(normalized[1:])}"
    if normalized not in S2_BAND_ASSETS:
        raise ValueError(f"Unsupported Sentinel-2 band {name!r}.")
    return normalized


def _validate_s2_output(
    path: Path,
    bands: list[str],
    scene_id: str,
    acquisition_date: str,
    *,
    aoi: Any = None,
    aoi_crs: str | CRS | None = None,
) -> None:
    with rasterio.open(path) as dataset:
        if dataset.count != len(bands) or list(dataset.descriptions) != bands:
            raise ValueError(f"Sentinel-2 output has incorrect bands/order: {path}")
        if dataset.crs is None or dataset.width <= 0 or dataset.height <= 0:
            raise ValueError(f"Sentinel-2 output has invalid CRS or dimensions: {path}")
        tags = dataset.tags()
        if tags.get("scene_id") != scene_id or tags.get("acquisition_date") != acquisition_date:
            raise ValueError(f"Sentinel-2 output provenance does not match scene {scene_id}: {path}")
        if aoi is not None:
            geometry = _coerce_geometry(aoi, aoi_crs)
            transformer = Transformer.from_crs("EPSG:4326", dataset.crs, always_xy=True)
            projected = transform_geometry(transformer.transform, geometry)
            left, bottom, right, top = dataset.bounds
            minx, miny, maxx, maxy = projected.bounds
            if not (left <= minx and bottom <= miny and right >= maxx and top >= maxy):
                raise ValueError(f"Sentinel-2 output does not cover the requested AOI: {path}")
        valid_count = 0
        for _, window in dataset.block_windows(1):
            values = dataset.read(window=window)
            valid = np.all(dataset.read_masks(window=window) > 0, axis=0)
            valid &= np.all(np.isfinite(values), axis=0)
            valid_count += int(valid.sum())
        if not valid_count:
            raise ValueError(f"Sentinel-2 output contains no finite valid pixels: {path}")


def _normalize_utc_timestamp(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _validated_scene(item: Any, *, collection: str, bands: list[str], start_day: date_type, end_day: date_type) -> dict[str, Any]:
    if not isinstance(item, dict) or item.get("type") != "Feature":
        raise ValueError("Earth Search returned a STAC item that is not a GeoJSON Feature.")
    scene_id = item.get("id")
    properties = item.get("properties")
    assets = item.get("assets")
    if not isinstance(scene_id, str) or not scene_id:
        raise ValueError("Earth Search returned a feature without a scene ID.")
    if not isinstance(properties, dict) or not isinstance(assets, dict):
        raise ValueError(f"Earth Search scene {scene_id} is missing properties or assets.")
    acquired_at = properties.get("datetime")
    if not isinstance(acquired_at, str) or len(acquired_at) < 10:
        raise ValueError(f"Earth Search scene {scene_id} has no valid acquisition datetime.")
    acquisition_day = date_type.fromisoformat(acquired_at[:10])
    if not start_day <= acquisition_day <= end_day:
        raise ValueError(f"Earth Search scene {scene_id} falls outside the requested date range.")

    eo_cloud_cover = properties.get("eo:cloud_cover")
    cloud_cover = None if eo_cloud_cover is None else float(eo_cloud_cover)
    asset_records: dict[str, dict[str, Any]] = {}
    for band in bands:
        asset = assets.get(S2_BAND_ASSETS[band])
        if isinstance(asset, dict) and isinstance(asset.get("href"), str) and asset["href"]:
            asset_records[band] = asset
    scl_asset = assets.get("scl")
    if not isinstance(scl_asset, dict) or not isinstance(scl_asset.get("href"), str) or not scl_asset["href"]:
        scl_asset = None
    return {
        "id": scene_id,
        "acquisition_date": acquisition_day.isoformat(),
        "acquisition_datetime_utc": _normalize_utc_timestamp(acquired_at),
        "catalog_created_utc": _normalize_utc_timestamp(properties.get("created")),
        "catalog_updated_utc": _normalize_utc_timestamp(properties.get("updated")),
        "sensor": "s2",
        "product_type": item.get("collection", collection),
        "bounds": item.get("bbox"),
        "geometry": item.get("geometry"),
        "crs": "EPSG:4326",
        "bands": list(asset_records),
        "cloud_coverage": cloud_cover,
        "source": "earth-search",
        "assets": asset_records,
        "scl_asset": scl_asset,
    }


def search_sentinel2_scenes(
    *,
    start_date: str | date_type,
    end_date: str | date_type | None = None,
    aoi: Any = None,
    bands: list[str] | None = None,
    max_results: int = 10,
    collection: str = "sentinel-2-l2a",
    cloud_cover_max: float | None = None,
    aoi_crs: str | CRS | None = None,
    sort_direction: str = "asc",
) -> list[dict[str, Any]]:
    """Query Earth Search STAC and return validated Sentinel-2 scene metadata."""
    start_day = _coerce_date(start_date)
    end_day = _coerce_date(end_date) if end_date is not None else start_day
    if start_day > end_day:
        raise ValueError(f"Start date {start_day} is later than end date {end_day}.")
    if max_results < 1:
        raise ValueError("max_results must be positive.")
    if sort_direction not in {"asc", "desc"}:
        raise ValueError("sort_direction must be 'asc' or 'desc'.")

    selected_bands = list(dict.fromkeys(_normalize_band_name(band) for band in (bands or DEFAULT_BANDS)))
    geometry = _coerce_geometry(aoi, aoi_crs)
    payload: dict[str, Any] = {
        "collections": [collection],
        "datetime": f"{start_day.isoformat()}T00:00:00Z/{end_day.isoformat()}T23:59:59Z",
        "limit": max_results,
        "sortby": [{"field": "properties.datetime", "direction": sort_direction}],
    }
    if geometry is not None:
        payload["intersects"] = mapping(geometry)

    response = requests.post(f"{STAC_URL}/search", json=payload, timeout=60)
    response.raise_for_status()
    result = response.json()
    if not isinstance(result, dict) or not isinstance(result.get("features"), list):
        raise ValueError("Earth Search returned an invalid STAC FeatureCollection.")

    records: list[dict[str, Any]] = []
    for item in result["features"]:
        scene = _validated_scene(item, collection=collection, bands=selected_bands, start_day=start_day, end_day=end_day)
        if scene["bands"] != selected_bands:
            continue
        if geometry is not None:
            feature_geometry = scene.get("geometry")
            if not isinstance(feature_geometry, dict):
                continue
            footprint = shape(feature_geometry)
            if footprint.is_empty or not footprint.is_valid:
                continue
            scene["aoi_covered"] = bool(footprint.covers(geometry))
            scene["aoi_coverage_percent"] = 100.0 if geometry.area == 0 else 100.0 * footprint.intersection(geometry).area / geometry.area
            if not scene["aoi_covered"]:
                continue
        else:
            scene["aoi_covered"] = True
            scene["aoi_coverage_percent"] = 100.0
        cloud_cover = scene["cloud_coverage"]
        if cloud_cover_max is not None and (cloud_cover is None or cloud_cover > cloud_cover_max):
            continue
        records.append(scene)
    return records


def inspect_s2_aoi_scl_coverage(
    scl_href: str,
    aoi: Any,
    *,
    aoi_crs: str | CRS | None = None,
    valid_classes: tuple[int, ...] = (2, 4, 5, 6),
) -> dict[str, Any]:
    """Inspect a Sentinel-2 SCL COG asset over an AOI window without downloading reflectance bands."""
    if rasterio is None:
        raise RuntimeError("rasterio is required to inspect Sentinel-2 SCL COG assets.")
    geometry = _coerce_geometry(aoi, aoi_crs)
    if geometry is None:
        raise ValueError("AOI geometry is required for AOI-level SCL inspection.")
    from src.acquisition.providers.cdse_nrt import asset_environment
    with asset_environment(scl_href), rasterio.open(scl_href) as src:
        if src.crs is None:
            raise ValueError(f"Sentinel-2 SCL asset has no CRS: {scl_href}")
        transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        projected = transform_geometry(transformer.transform, geometry)
        left, bottom, right, top = projected.bounds
        if (left < src.bounds.left or bottom < src.bounds.bottom or
                right > src.bounds.right or top > src.bounds.top):
            # A clear sliver at a tile edge cannot certify the selected region.
            return {"aoi_pixel_count": 0, "valid_pixel_count": 0, "aoi_valid_percent": 0.0, "class_counts": {}}
        requested = from_bounds(*projected.bounds, transform=src.transform)
        window = Window(
            max(0, math.floor(requested.col_off)),
            max(0, math.floor(requested.row_off)),
            min(src.width, math.ceil(requested.col_off + requested.width)) - max(0, math.floor(requested.col_off)),
            min(src.height, math.ceil(requested.row_off + requested.height)) - max(0, math.floor(requested.row_off)),
        )
        if window.width <= 0 or window.height <= 0:
            return {"aoi_pixel_count": 0, "valid_pixel_count": 0, "aoi_valid_percent": 0.0, "class_counts": {}}
        values = src.read(1, window=window)
        inside = geometry_mask(
            [mapping(projected)],
            out_shape=values.shape,
            transform=src.window_transform(window),
            invert=True,
        )
        aoi_vals = values[inside]
        if aoi_vals.size == 0:
            return {"aoi_pixel_count": 0, "valid_pixel_count": 0, "aoi_valid_percent": 0.0, "class_counts": {}}
        classes, counts = np.unique(aoi_vals, return_counts=True)
        class_counts = {str(int(k)): int(v) for k, v in zip(classes, counts, strict=True)}
        valid_count = int(np.isin(aoi_vals, valid_classes).sum())
        total_count = int(aoi_vals.size)
        return {
            "aoi_pixel_count": total_count,
            "valid_pixel_count": valid_count,
            "aoi_valid_percent": round(100.0 * valid_count / total_count, 4),
            "class_counts": class_counts,
        }


def search_stac_items(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    """Alias for STAC scene search."""
    return search_sentinel2_scenes(*args, **kwargs)


def download_sentinel2(
    out_folder: str | Path | None = None,
    date: str | date_type | None = None,
    mgrs: str | None = None,
    *args: Any,
    aoi: Any = None,
    bands: list[str] | None = None,
    force_recreate: bool = False,
    max_cloud_cover: float | None = None,
    collection: str = "sentinel-2-l2a",
    aoi_crs: str | CRS | None = None,
    start_date: str | date_type | None = None,
    end_date: str | date_type | None = None,
    scene_id: str | None = None,
    scene: dict[str, Any] | None = None,
    **kwargs: Any,
) -> str:
    """Download a cropped, aligned Sentinel-2 COG stack for an exact date and AOI."""
    if rasterio is None:
        raise RuntimeError("rasterio is required to download Sentinel-2 COG assets.")
    requested_start = _coerce_date(start_date if start_date is not None else date if date is not None else kwargs.get("start_date"))
    requested_end = _coerce_date(end_date) if end_date is not None else requested_start
    if requested_start > requested_end:
        raise ValueError(f"Start date {requested_start} is later than end date {requested_end}.")
    selected_bands = list(dict.fromkeys(_normalize_band_name(band) for band in (bands or DEFAULT_BANDS)))
    if scene is not None and (scene_id is None or scene.get("id") == scene_id) and all(b in scene.get("assets", {}) for b in selected_bands):
        chosen = scene
    else:
        search_limit = 100 if scene_id is not None else 5
        scenes = search_sentinel2_scenes(
            start_date=requested_start,
            end_date=requested_end,
            aoi=aoi,
            aoi_crs=aoi_crs,
            bands=selected_bands,
            max_results=search_limit,
            collection=collection,
            cloud_cover_max=max_cloud_cover,
        )
        if scene_id is not None:
            scenes = [item for item in scenes if item["id"] == scene_id]
        if not scenes:
            raise FileNotFoundError(
                f"No Sentinel-2 scene with all requested bands is available for "
                f"{requested_start.isoformat()}..{requested_end.isoformat()} and AOI {aoi!r}."
            )
        scenes.sort(key=lambda item: (float("inf") if item["cloud_coverage"] is None else item["cloud_coverage"], item["id"]))
        chosen = scenes[0]
    date_value = date_type.fromisoformat(chosen["acquisition_date"])
    output_dir = Path(out_folder) if out_folder is not None else Path.cwd() / "downloads" / "sentinel2"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"s2_{date_value.isoformat()}_{chosen['id'].replace('/', '_')}.tif"
    if output_path.exists() and not force_recreate:
        _validate_s2_output(
            output_path,
            selected_bands,
            chosen["id"],
            chosen["acquisition_date"],
            aoi=aoi,
            aoi_crs=aoi_crs,
        )
        return str(output_path)

    geometry = _coerce_geometry(aoi, aoi_crs)
    output_tmp = output_path.with_name(f".{output_path.name}.partial")
    try:
        reference_band = "B2" if "B2" in selected_bands else selected_bands[0]
        with rasterio.open(chosen["assets"][reference_band]["href"]) as reference:
            if reference.crs is None:
                raise ValueError(f"Sentinel-2 reference asset for {reference_band} has no CRS.")
            if geometry is None:
                window = Window(0, 0, reference.width, reference.height)
                target_crs = reference.crs
                target_geometry = None
            else:
                target_crs = reference.crs
                transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
                target_geometry = transform_geometry(transformer.transform, geometry)
                requested_window = from_bounds(*target_geometry.bounds, transform=reference.transform)
                col_start = math.floor(requested_window.col_off)
                row_start = math.floor(requested_window.row_off)
                col_stop = math.ceil(requested_window.col_off + requested_window.width)
                row_stop = math.ceil(requested_window.row_off + requested_window.height)
                window = Window(col_start, row_start, col_stop - col_start, row_stop - row_start).intersection(
                    Window(0, 0, reference.width, reference.height)
                )
                if window.width <= 0 or window.height <= 0:
                    raise ValueError(f"Sentinel-2 scene {chosen['id']} does not cover the requested AOI.")

            target_transform = reference.window_transform(window)
            width, height = int(window.width), int(window.height)
            profile = reference.profile.copy()
            profile.update(
                driver="GTiff",
                width=width,
                height=height,
                count=len(selected_bands),
                transform=target_transform,
                crs=target_crs,
                compress="lzw",
                nodata=0,
            )
            with rasterio.open(output_tmp, "w", **profile) as output:
                for index, band in enumerate(selected_bands, start=1):
                    with rasterio.open(chosen["assets"][band]["href"]) as source:
                        if source.crs is None:
                            raise ValueError(f"Sentinel-2 asset for {band} has no CRS.")
                        target_bounds = rasterio.transform.array_bounds(height, width, target_transform)
                        source_bounds = transform_bounds(target_crs, source.crs, *target_bounds, densify_pts=21)
                        requested_source_window = from_bounds(*source_bounds, transform=source.transform)
                        source_col_start = max(0, math.floor(requested_source_window.col_off) - 2)
                        source_row_start = max(0, math.floor(requested_source_window.row_off) - 2)
                        source_col_stop = min(
                            source.width,
                            math.ceil(requested_source_window.col_off + requested_source_window.width) + 2,
                        )
                        source_row_stop = min(
                            source.height,
                            math.ceil(requested_source_window.row_off + requested_source_window.height) + 2,
                        )
                        source_window = Window(
                            source_col_start,
                            source_row_start,
                            source_col_stop - source_col_start,
                            source_row_stop - source_row_start,
                        )
                        if source_window.width <= 0 or source_window.height <= 0:
                            raise ValueError(f"Sentinel-2 band {band} does not cover the requested AOI.")
                        source_values = source.read(1, window=source_window)
                        destination = np.zeros((height, width), dtype=profile["dtype"])
                        reproject(
                            source=source_values,
                            destination=destination,
                            src_transform=source.window_transform(source_window),
                            src_crs=source.crs,
                            src_nodata=source.nodata,
                            dst_transform=target_transform,
                            dst_crs=target_crs,
                            dst_nodata=0,
                            resampling=Resampling.bilinear,
                        )
                        if target_geometry is not None:
                            inside = geometry_mask([mapping(target_geometry)], out_shape=(height, width), transform=target_transform, invert=True)
                            destination[~inside] = 0
                        output.write(destination, index)
                        output.set_band_description(index, band)
                output.update_tags(
                    scene_id=chosen["id"],
                    acquisition_date=chosen["acquisition_date"],
                    acquisition_datetime_utc=chosen.get("acquisition_datetime_utc") or "",
                    collection=collection,
                    source=chosen["source"],
                    cloud_cover="" if chosen["cloud_coverage"] is None else chosen["cloud_coverage"],
                    mgrs=mgrs or "",
                    scl_asset_href=chosen["scl_asset"]["href"] if chosen.get("scl_asset") else "",
                )
        output_tmp.replace(output_path)
        _validate_s2_output(
            output_path,
            selected_bands,
            chosen["id"],
            chosen["acquisition_date"],
            aoi=aoi,
            aoi_crs=aoi_crs,
        )
    finally:
        if output_tmp.exists():
            output_tmp.unlink()
    return str(output_path)
