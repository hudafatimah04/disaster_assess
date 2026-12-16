"""Load and cache OSM building footprints for damage-raster areas."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import tempfile
import time
from pathlib import Path

import geopandas as gpd
from shapely import make_valid
from shapely.errors import GEOSException
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, box
from shapely.ops import unary_union

try:
    import osmnx as ox
except ImportError:
    ox = None

logger = logging.getLogger(__name__)
BUILDING_TAGS = {"building": True}


def _empty_buildings() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"geometry": gpd.GeoSeries([], crs="EPSG:4326")},
        geometry="geometry",
        crs="EPSG:4326",
    )


def _polygon_parts(geometry):
    if isinstance(geometry, Polygon):
        return [geometry]
    if isinstance(geometry, (MultiPolygon, GeometryCollection)):
        return [part for child in geometry.geoms for part in _polygon_parts(child)]
    return []


def normalize_building_geometries(
    features: gpd.GeoDataFrame,
    bounds: tuple[float, float, float, float],
    *,
    source: str,
) -> gpd.GeoDataFrame:
    """Keep valid polygon footprints intersecting a WGS84 bbox."""
    if features.empty:
        return _empty_buildings()
    if features.crs is None:
        raise ValueError(f"{source} building footprints have no CRS.")
    if features.geometry.name not in features.columns:
        raise ValueError(f"{source} building footprints have no active geometry column.")

    min_lon, min_lat, max_lon, max_lat = bounds
    area = box(min_lon, min_lat, max_lon, max_lat)
    geographic = features.to_crs("EPSG:4326")
    records = []
    skipped = 0

    for _, row in geographic.iterrows():
        geometry = row.geometry
        if geometry is None or geometry.is_empty:
            skipped += 1
            continue
        try:
            repaired = geometry if geometry.is_valid else make_valid(geometry)
            polygons = _polygon_parts(repaired)
            if not polygons:
                skipped += 1
                continue
            geometry = unary_union(polygons)
            if not geometry.is_valid:
                geometry = make_valid(geometry)
            polygons = _polygon_parts(geometry)
            if not polygons:
                skipped += 1
                continue
            geometry = unary_union(polygons)
        except GEOSException as error:
            logger.warning("Skipping invalid %s building geometry: %s", source, error)
            skipped += 1
            continue

        if geometry.is_empty or not geometry.is_valid or not geometry.intersects(area):
            continue
        record = row.drop(labels=[geographic.geometry.name]).to_dict()
        record["geometry"] = geometry
        records.append(record)

    if skipped:
        logger.warning("Skipped %s invalid or non-polygon %s building feature(s).", skipped, source)
    if not records:
        return _empty_buildings()
    return gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:4326").reset_index(drop=True)


def _validated_bounds(bounds) -> tuple[float, float, float, float]:
    if len(bounds) != 4:
        raise ValueError("Bounds must be (min_lon, min_lat, max_lon, max_lat) in EPSG:4326.")
    west, south, east, north = map(float, bounds)
    if not all(math.isfinite(value) for value in (west, south, east, north)):
        raise ValueError("Building-footprint bounds must be finite.")
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError("Building-footprint bounds must be a non-empty WGS84 bounding box.")
    return west, south, east, north


def _cache_path(cache_dir: Path, bounds: tuple[float, float, float, float]):
    key_data = {
        "bounds": [round(value, 8) for value in bounds],
        "tags": BUILDING_TAGS,
    }
    key = hashlib.sha256(json.dumps(key_data, sort_keys=True).encode("utf-8")).hexdigest()[:24]
    return cache_dir / f"buildings-{key}.geojson", key


def _read_cache(path: Path, cache_key: str, bounds) -> gpd.GeoDataFrame:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("cache_key") != cache_key or not isinstance(payload.get("features"), list):
        raise ValueError("Cached OSM building footprints do not match the requested bounding box.")
    if not payload["features"]:
        return _empty_buildings()
    features = gpd.GeoDataFrame.from_features(payload["features"], crs="EPSG:4326")
    return normalize_building_geometries(features, bounds, source="cached OSM")


def _write_cache(features: gpd.GeoDataFrame, path: Path, cache_key: str) -> None:
    payload = {"cache_key": cache_key, "features": json.loads(features.to_json())["features"]}
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f"{path.stem}-",
        suffix=".geojson",
        dir=path.parent,
        delete=False,
    ) as temp_file:
        temp_path = Path(temp_file.name)
        json.dump(payload, temp_file, allow_nan=False)
    try:
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def _download_buildings(bounds) -> gpd.GeoDataFrame:
    if ox is None:
        raise RuntimeError("OSMnx is not installed; cannot download building footprints.")
    return ox.features_from_bbox(bounds, tags=BUILDING_TAGS)


def load_building_footprints(
    bounds,
    *,
    local_path: str | Path | None = None,
    cache_dir: str | Path,
    cache_ttl_hours: float = 24.0,
) -> tuple[gpd.GeoDataFrame, str]:
    """Load AOI footprints locally or from OSM, using stale cache when offline."""
    bounds = _validated_bounds(bounds)
    if cache_ttl_hours <= 0:
        raise ValueError("OSM building-footprint cache TTL must be positive.")

    if local_path is not None:
        path = Path(local_path).expanduser()
        if path.is_file():
            buildings = normalize_building_geometries(
                gpd.read_file(path),
                bounds,
                source=f"local {path}",
            )
            if not buildings.empty:
                return buildings, "local"
            logger.info("No local building footprints intersect bbox %s; checking OSM.", bounds)

    cache_root = Path(cache_dir)
    try:
        cache_root.mkdir(parents=True, exist_ok=True)
    except OSError:
        logger.warning("Unable to create OSM building cache directory %s.", cache_root, exc_info=True)
        cache_file = None
        cache_key = None
    else:
        cache_file, cache_key = _cache_path(cache_root, bounds)

    stale_buildings = None
    cache_ttl_seconds = cache_ttl_hours * 3600
    if cache_file is not None and cache_file.is_file():
        try:
            cached = _read_cache(cache_file, cache_key, bounds)
            if time.time() - cache_file.stat().st_mtime <= cache_ttl_seconds:
                logger.info("Using cached OSM building footprints: %s", cache_file)
                return cached, "cache"
            stale_buildings = cached
            logger.info("OSM building-footprint cache expired; refreshing bbox %s.", bounds)
        except (OSError, ValueError, json.JSONDecodeError):
            logger.warning("Ignoring invalid OSM building cache %s.", cache_file, exc_info=True)

    try:
        logger.info("Downloading OSM building footprints for bbox %s.", bounds)
        downloaded = normalize_building_geometries(
            _download_buildings(bounds),
            bounds,
            source="OSM",
        )
        if cache_file is not None:
            try:
                _write_cache(downloaded, cache_file, cache_key)
            except OSError:
                logger.warning("Unable to cache OSM building footprints at %s.", cache_file, exc_info=True)
        return downloaded, "osm" if not downloaded.empty else "unavailable"
    except Exception:
        if stale_buildings is not None:
            logger.exception("OSM building download failed; using stale cache for bbox %s.", bounds)
            return stale_buildings, "stale-cache"
        logger.exception("OSM building-footprint download failed for bbox %s.", bounds)
        return _empty_buildings(), "unavailable"


def resolve_building_damage(
    damage_gdf: gpd.GeoDataFrame,
    *,
    bounds: tuple[float, float, float, float] | None = None,
    local_path: str | Path | None = None,
    cache_dir: str | Path,
    cache_ttl_hours: float = 24.0,
) -> tuple[gpd.GeoDataFrame | None, str]:
    """Classify real footprints by greatest overlap, or request raster fallback."""
    if damage_gdf.crs is None:
        raise ValueError("Damage polygons have no CRS.")
    damage_geographic = damage_gdf.to_crs("EPSG:4326")
    bounds = _validated_bounds(tuple(bounds or damage_geographic.total_bounds))
    buildings, source = load_building_footprints(
        bounds,
        local_path=local_path,
        cache_dir=cache_dir,
        cache_ttl_hours=cache_ttl_hours,
    )
    if buildings.empty:
        return None, "raster"

    from app.gis.raster_parser import classify_building_footprints

    classified = classify_building_footprints(buildings, damage_geographic, bounds=bounds)
    classified["footprint"] = True
    return classified, source
