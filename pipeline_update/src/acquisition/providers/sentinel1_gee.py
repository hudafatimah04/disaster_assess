"""Sentinel-1 provider wrappers built on Earth Engine conventions."""

from __future__ import annotations

import json
from datetime import date as date_type, datetime, timedelta, timezone

UTC = timezone.utc
from pathlib import Path
from typing import Any

try:
    import ee
except ImportError:  # pragma: no cover - optional in lightweight test environments
    ee = None

try:
    import geemap
except ImportError:  # pragma: no cover - optional in lightweight test environments
    geemap = None

import numpy as np

try:
    import rasterio
except ImportError:  # pragma: no cover - optional in lightweight test environments
    rasterio = None

from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform as transform_geometry

from src.utils.gee import mosaic_by_date, shapely_to_gee


def _ee_timestamp_to_utc(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        seconds = float(value) / 1000.0 if float(value) > 1e12 else float(value)
        return datetime.fromtimestamp(seconds, tz=UTC).isoformat().replace("+00:00", "Z")
    if isinstance(value, str) and value.strip():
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
    return None


def _coerce_ee_date(value: str | date_type | ee.Date) -> ee.Date:
    if isinstance(value, ee.Date):
        return value
    if isinstance(value, date_type):
        return ee.Date(value.isoformat())
    return ee.Date(str(value))


def _coerce_geometry(geo: Any, geo_crs: str | None = None) -> Any:
    if geo is None:
        return None
    if hasattr(geo, "geom_type"):
        if geo_crs and geo_crs.upper() != "EPSG:4326":
            transformer = Transformer.from_crs(geo_crs, "EPSG:4326", always_xy=True)
            geo = transform_geometry(transformer.transform, geo)
        return shapely_to_gee(geo)
    if isinstance(geo, dict) and "coordinates" in geo:
        geometry = shape(geo)
        if geo_crs and geo_crs.upper() != "EPSG:4326":
            transformer = Transformer.from_crs(geo_crs, "EPSG:4326", always_xy=True)
            geometry = transform_geometry(transformer.transform, geometry)
        return shapely_to_gee(geometry)
    return geo


def _raster_covers_aoi(dataset: rasterio.DatasetReader, geo: Any, geo_crs: str | None) -> bool:
    if geo is None:
        return True
    if hasattr(geo, "geom_type"):
        geometry = geo
    elif isinstance(geo, dict) and ("coordinates" in geo or "geometry" in geo):
        geometry = shape(geo["geometry"] if "geometry" in geo else geo)
    else:
        return False
    source_crs = geo_crs or "EPSG:4326"
    transformer = Transformer.from_crs(source_crs, dataset.crs, always_xy=True)
    projected = transform_geometry(transformer.transform, geometry)
    left, bottom, right, top = dataset.bounds
    minx, miny, maxx, maxy = projected.bounds
    return left <= minx and bottom <= miny and right >= maxx and top >= maxy


def _build_ee_collection(
    start_date: str | date_type | Any,
    end_date: str | date_type | Any | None = None,
    *,
    geo: Any = None,
    geo_crs: str | None = None,
    direction: str | None = None,
    orbit_number: int | None = None,
    id_: str | list[str] | None = None,
) -> Any:
    """Create the filtered Sentinel-1 collection for a date range and AOI."""
    if ee is None:
        raise RuntimeError("earthengine-api (`ee`) is required for Sentinel-1 acquisition.")
    start_day = start_date if isinstance(start_date, date_type) else date_type.fromisoformat(str(start_date))
    end_day = end_date if isinstance(end_date, date_type) else date_type.fromisoformat(str(end_date)) if end_date is not None else start_day
    geo_ee = _coerce_geometry(geo, geo_crs)

    collection = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )

    if id_ is None:
        collection = collection.filterDate(_coerce_ee_date(start_day), _coerce_ee_date(end_day + timedelta(days=1)))
        if orbit_number is not None:
            collection = collection.filter(ee.Filter.eq("relativeOrbitNumber_start", orbit_number))
        if direction is not None:
            collection = collection.filter(ee.Filter.eq("orbitProperties_pass", direction))
    else:
        if isinstance(id_, str):
            collection = collection.filter(ee.Filter.eq("system:index", id_))
        else:
            collection = collection.filter(ee.Filter.inList("system:index", id_))

    if geo_ee is not None:
        collection = collection.filterBounds(geo_ee)

    return collection.map(
        lambda img: img.set(
            {
                "id_": img.id(),
                "scene_footprint": img.geometry(),
                "date": img.date().format("YYYY-MM-dd"),
                "orbit_number": img.get("relativeOrbitNumber_start"),
                "orbit_direction": img.get("orbitProperties_pass"),
            }
        )
    ).sort("system:time_start")


def get_s1_collection(
    start_date: str | date_type | ee.Date,
    end_date: str | date_type | ee.Date | None = None,
    *,
    geo: Any = None,
    geo_crs: str | None = None,
    direction: str | None = None,
    orbit_number: int | None = None,
    id_: str | list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return serialisable metadata for Sentinel-1 scenes matching the AOI and date range."""
    collection = _build_ee_collection(start_date, end_date, geo=geo, geo_crs=geo_crs, direction=direction, orbit_number=orbit_number, id_=id_)
    items = collection.getInfo().get("features", [])
    records: list[dict[str, Any]] = []
    for item in items:
        properties = item.get("properties", {})
        geometry = item.get("geometry") or properties.get("scene_footprint") or properties.get("system:footprint")
        scene_id = properties.get("system:index") or str(item.get("id", "")).rsplit("/", 1)[-1]
        bounds = None
        if geometry is not None:
            try:
                bounds = list(shape(geometry).bounds)
            except Exception:  # pragma: no cover - invalid geometry metadata from GEE
                bounds = None
        records.append(
            {
                "id": scene_id,
                "acquisition_date": properties.get("date") or str(properties.get("system:time_start") or "")[:10],
                "acquisition_datetime_utc": _ee_timestamp_to_utc(properties.get("system:time_start")),
                "sensor": "s1",
                "product_type": "COPERNICUS/S1_GRD",
                "relative_orbit": properties.get("relativeOrbitNumber_start") or orbit_number,
                "orbit_direction": properties.get("orbitProperties_pass") or direction,
                "bounds": bounds,
                "geometry": geometry,
                "crs": "EPSG:4326",
                "bands": ["VV", "VH"],
                "source": "gee-provider",
            }
        )
    return records


def list_s1_scenes(
    *,
    start_date: str | date_type | ee.Date,
    end_date: str | date_type | ee.Date | None = None,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Compatibility wrapper for scene discovery."""
    return get_s1_collection(start_date, end_date, **kwargs)


def download_sentinel1(
    folder: str | Path,
    date: str | date_type | None = None,
    orbit_number: int | None = None,
    geo: Any = None,
    bands: list[str] | None = None,
    crs: str | None = None,
    clip_to_geo: bool = True,
    force_recreate: bool = False,
    direction: str | None = None,
    geo_crs: str | None = None,
    scene_id: str | None = None,
    acquisition_datetime_utc: str | None = None,
    **_: Any,
) -> str:
    """Download a Sentinel-1 scene from Google Earth Engine for a date and AOI."""
    if rasterio is None:
        raise RuntimeError("rasterio is required to validate and save Sentinel-1 GeoTIFFs.")
    if geemap is None:
        raise RuntimeError("geemap is required to export Sentinel-1 GeoTIFFs from Google Earth Engine.")
    date_value = date.isoformat() if isinstance(date, date_type) else str(date)
    out_dir = Path(folder)
    filename = out_dir / f"s1_{date_value}{f'_o{orbit_number}' if orbit_number is not None else ''}.tif"
    if filename.exists() and not force_recreate:
        with rasterio.open(filename) as existing:
            ids = json.loads(existing.tags().get("scene_ids", "[]"))
            if (
                existing.count == len(bands or ["VV", "VH"])
                and list(existing.descriptions) == (bands or ["VV", "VH"])
                and existing.crs is not None
                and existing.width > 0
                and existing.height > 0
                and (scene_id is None or scene_id in ids)
                and existing.tags().get("acquisition_date") == date_value
                and existing.crs is not None
                and _raster_covers_aoi(existing, geo, geo_crs)
            ):
                values = existing.read()
                valid = np.all(existing.read_masks() > 0, axis=0)
                if valid.any() and np.isfinite(values[:, valid]).all():
                    return str(filename)
        raise ValueError(f"Existing Sentinel-1 output is not a valid copy of the requested scene: {filename}")

    day = date_type.fromisoformat(date_value)
    collection = _build_ee_collection(
        day,
        day,
        geo=geo,
        geo_crs=geo_crs,
        orbit_number=orbit_number,
        direction=direction,
        id_=scene_id,
    )
    size = int(collection.size().getInfo())
    if size == 0:
        raise FileNotFoundError(f"No Sentinel-1 scene was found for AOI/date {date_value!r} and orbit {orbit_number!r}.")

    scene_ids = collection.aggregate_array("system:index").getInfo()
    if scene_id is not None and scene_ids != [scene_id]:
        raise ValueError(f"Sentinel-1 query returned scene IDs {scene_ids}; expected only {scene_id}.")
    source_image = collection.first()
    projection_band = bands[0] if bands else "VV"
    source_projection = source_image.select(projection_band).projection()
    if size > 1:
        collection = mosaic_by_date(collection)
    image = collection.first()
    if bands is not None:
        image = image.select(bands)
    image = image.setDefaultProjection(source_projection)
    out_dir.mkdir(parents=True, exist_ok=True)
    region = _coerce_geometry(geo, geo_crs) if clip_to_geo and geo is not None else None
    image_crs = image.select(0).projection().crs().getInfo() if crs is None else crs
    geemap.download_ee_image(image, str(filename), region=region, scale=10, dtype="float32", crs=image_crs)
    if not filename.is_file():
        raise RuntimeError(f"Earth Engine export completed without creating the expected raster: {filename}")
    with rasterio.open(filename, "r+") as dataset:
        if bands is not None and dataset.count != len(bands):
            raise ValueError(f"Sentinel-1 output has {dataset.count} bands; expected {len(bands)}.")
        if dataset.crs is None:
            raise ValueError(f"Sentinel-1 output has no CRS: {filename}")
        if dataset.width <= 0 or dataset.height <= 0:
            raise ValueError(f"Sentinel-1 output has invalid dimensions: {filename}")
        if not _raster_covers_aoi(dataset, geo, geo_crs):
            raise ValueError(f"Sentinel-1 output does not cover the requested AOI: {filename}")
        if bands is not None:
            for index, band in enumerate(bands, start=1):
                dataset.set_band_description(index, band)
        values = dataset.read()
        valid = np.all(dataset.read_masks() > 0, axis=0)
        if not valid.any() or not np.isfinite(values[:, valid]).all():
            raise ValueError(f"Sentinel-1 output contains no finite valid data: {filename}")
        dataset.update_tags(
            scene_ids=json.dumps(scene_ids),
            acquisition_date=date_value,
            acquisition_datetime_utc=acquisition_datetime_utc or "",
            relative_orbit="" if orbit_number is None else orbit_number,
            orbit_direction=direction or "",
            source="Google Earth Engine COPERNICUS/S1_GRD",
        )
    return str(filename)
