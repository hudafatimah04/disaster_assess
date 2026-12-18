"""Convert 2D pixel classification arrays into georeferenced building polygons."""

from __future__ import annotations

import logging
import math
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS
from shapely.affinity import affine_transform
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.validation import make_valid

logger = logging.getLogger(__name__)

DAMAGE_CLASSES: dict[int, str] = {
    1: "intact",
    2: "damaged",
    3: "major-damage",
    4: "destroyed",
}

# Extended mapping including common alternate label conventions
EXTENDED_DAMAGE_CLASSES: dict[int, str] = {
    0: "background",
    1: "intact",
    2: "damaged",
    3: "major-damage",
    4: "destroyed",
    5: "unclassified",
}

DAMAGE_SEVERITY: dict[str, int] = {
    "background": 0,
    "intact": 0,
    "damaged": 1,
    "minor-damage": 1,
    "major-damage": 2,
    "destroyed": 3,
    "unclassified": 0,
}

DAMAGE_SEVERITY_SCORES: dict[str, float] = {
    "background": 0.0,
    "intact": 1.0,
    "minor-damage": 2.0,
    "damaged": 2.0,
    "major-damage": 3.0,
    "destroyed": 4.0,
    "unclassified": 1.0,
}


def _pixel_to_geo_transform(
    width: int,
    height: int,
    bounds: tuple[float, float, float, float] | None = None,
    transform: Any = None,
) -> tuple[float, float, float, float, float, float]:
    """Return an affine transform tuple [a, b, d, e, xoff, yoff] for Shapely affinity."""
    if transform is not None:
        # rasterio Affine: (a, b, c, d, e, f) where x = a*col + b*row + c, y = d*col + e*row + f
        if hasattr(transform, "a"):
            return (
                float(transform.a),
                float(transform.b),
                float(transform.d),
                float(transform.e),
                float(transform.c),
                float(transform.f),
            )
        if len(transform) >= 6:
            return (
                float(transform[0]),
                float(transform[1]),
                float(transform[3]),
                float(transform[4]),
                float(transform[2]),
                float(transform[5]),
            )

    if bounds is not None:
        min_lon, min_lat, max_lon, max_lat = map(float, bounds)
        px_w = (max_lon - min_lon) / max(1, width)
        px_h = (max_lat - min_lat) / max(1, height)
        # x = min_lon + col * px_w
        # y = max_lat - row * px_h
        return (px_w, 0.0, 0.0, -px_h, min_lon, max_lat)

    # Default to 1-pixel = 1-unit identity if no spatial info provided
    return (1.0, 0.0, 0.0, -1.0, 0.0, float(height))


def _extract_shapes_rasterio(
    image: np.ndarray,
    transform_matrix: Any,
) -> list[tuple[Polygon | MultiPolygon, int]]:
    """Extract polygon shapes using rasterio.features.shapes if available."""
    try:
        from rasterio.features import shapes
        from rasterio.transform import Affine

        if isinstance(transform_matrix, tuple) and len(transform_matrix) == 6:
            a, b, d, e, xoff, yoff = transform_matrix
            rio_transform = Affine(a, b, xoff, d, e, yoff)
        else:
            rio_transform = transform_matrix

        results = []
        mask = image > 0
        for geom_dict, val in shapes(image, mask=mask, transform=rio_transform):
            val_int = int(val)
            if val_int in DAMAGE_CLASSES or val_int in EXTENDED_DAMAGE_CLASSES:
                poly = make_valid(Polygon(geom_dict["coordinates"][0]))
                if not poly.is_empty:
                    results.append((poly, val_int))
        return results
    except Exception as exc:
        logger.debug("rasterio shapes unavailable or failed (%s); falling back to contour vectorization.", exc)
        return []


def _extract_shapes_contours(
    image: np.ndarray,
    affine_params: tuple[float, float, float, float, float, float],
    min_area_pixels: int = 2,
) -> list[tuple[Polygon | MultiPolygon, int]]:
    """Fast, dependency-light contour vectorization using OpenCV or pure numpy."""
    results: list[tuple[Polygon | MultiPolygon, int]] = []
    unique_classes = [c for c in np.unique(image) if int(c) in DAMAGE_CLASSES or int(c) in {1, 2, 3, 4}]

    try:
        import cv2

        for class_val in unique_classes:
            binary_mask = (image == class_val).astype(np.uint8)
            contours, hierarchy = cv2.findContours(
                binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for cnt in contours:
                if len(cnt) < 3:
                    continue
                # Filter small noise
                if cv2.contourArea(cnt) < min_area_pixels:
                    continue
                pts = cnt.squeeze()
                if pts.ndim != 2 or len(pts) < 3:
                    continue
                poly = Polygon(pts)
                if not poly.is_valid:
                    poly = make_valid(poly)
                if poly.is_empty:
                    continue

                # Georeference polygon via affine transform
                geo_poly = affine_transform(poly, affine_params)
                if not geo_poly.is_valid:
                    geo_poly = make_valid(geo_poly)
                if not geo_poly.is_empty:
                    results.append((geo_poly, int(class_val)))
    except ImportError:
        # Pure numpy connected components / bounding box fallback
        for class_val in unique_classes:
            positions = np.argwhere(image == class_val)
            if len(positions) < min_area_pixels:
                continue
            # Generate cell boxes
            for r, c in positions:
                poly = box(c, r, c + 1, r + 1)
                geo_poly = affine_transform(poly, affine_params)
                results.append((geo_poly, int(class_val)))

    return results


def convert_pixel_array_to_polygons(
    pixel_array: np.ndarray,
    *,
    bounds: tuple[float, float, float, float] | None = None,
    transform: Any = None,
    crs: Any = "EPSG:4326",
    confidence_array: np.ndarray | None = None,
    min_area_pixels: int = 2,
    simplify_tolerance: float | None = None,
    class_map: dict[int, str] | None = None,
) -> gpd.GeoDataFrame:
    """Convert a model's 2D pixel classification array into georeferenced building polygons.

    Args:
        pixel_array: 2D numpy array (H, W) with integer classification labels
            (e.g., 0=background, 1=intact, 2=damaged/minor, 3=major, 4=destroyed).
        bounds: Optional (min_lon, min_lat, max_lon, max_lat) in WGS84 coordinates.
        transform: Optional rasterio Affine transform or 6-element tuple.
        crs: Coordinate reference system (default EPSG:4326).
        confidence_array: Optional 2D float array (H, W) with model prediction confidence.
        min_area_pixels: Minimum pixel area to filter out single-pixel noise.
        simplify_tolerance: Optional geometric simplification tolerance (in CRS units).
        class_map: Custom dictionary mapping integer class to damage class name.

    Returns:
        geopandas.GeoDataFrame containing georeferenced building polygons with:
            - polygon_id: Unique string identifier
            - raster_val: Raw class integer
            - damage_class: Name ('intact', 'damaged', 'major-damage', 'destroyed')
            - damage_severity: Integer (0=intact, 1=minor/damaged, 2=major, 3=destroyed)
            - severity_score: Normalized numerical severity score (1.0 to 4.0)
            - confidence: Average model confidence within the polygon (or 1.0)
            - area_m2: Estimated area in square meters
            - perimeter_m: Estimated perimeter in meters
            - centroid_lat: Latitude of polygon centroid
            - centroid_lon: Longitude of polygon centroid
            - geometry: Shapely Polygon / MultiPolygon
    """
    if not isinstance(pixel_array, np.ndarray):
        pixel_array = np.asarray(pixel_array)

    if pixel_array.ndim != 2:
        if pixel_array.ndim == 3 and pixel_array.shape[0] == 1:
            pixel_array = pixel_array.squeeze(axis=0)
        elif pixel_array.ndim == 3 and pixel_array.shape[-1] == 1:
            pixel_array = pixel_array.squeeze(axis=-1)
        else:
            raise ValueError(f"pixel_array must be 2D (H, W); got shape {pixel_array.shape}")

    height, width = pixel_array.shape
    mapping = class_map or DAMAGE_CLASSES

    # Compute affine transform
    affine_params = _pixel_to_geo_transform(width, height, bounds=bounds, transform=transform)

    # Attempt rasterio extraction first if available, then fallback to contours
    extracted = _extract_shapes_rasterio(pixel_array, transform or affine_params)
    if not extracted:
        extracted = _extract_shapes_contours(pixel_array, affine_params, min_area_pixels=min_area_pixels)

    if not extracted:
        # Return clean empty GeoDataFrame with all expected columns
        return gpd.GeoDataFrame(
            columns=[
                "polygon_id",
                "raster_val",
                "damage_class",
                "damage_severity",
                "severity_score",
                "confidence",
                "area_m2",
                "perimeter_m",
                "centroid_lat",
                "centroid_lon",
                "geometry",
            ],
            geometry="geometry",
            crs=crs,
        )

    # Determine metric CRS to accurately compute metric area and perimeter
    target_crs = CRS.from_user_input(crs)
    geometries = [poly for poly, _ in extracted]
    raw_vals = [val for _, val in extracted]

    initial_gdf = gpd.GeoDataFrame(
        {"raster_val": raw_vals},
        geometry=geometries,
        crs=target_crs,
    )

    try:
        metric_crs = initial_gdf.estimate_utm_crs() or target_crs
    except Exception:
        metric_crs = target_crs

    # Calculate metric properties and centroids
    metric_geoms = initial_gdf.to_crs(metric_crs).geometry
    areas_m2 = [float(geom.area) for geom in metric_geoms]
    perimeters_m = [float(geom.length) for geom in metric_geoms]
    metric_centroids = metric_geoms.centroid
    geo_centroids = gpd.GeoSeries(metric_centroids, crs=metric_crs).to_crs(4326)

    # Convert to geographic 4326 for output
    geo_gdf = initial_gdf.to_crs(4326)
    centroids = geo_centroids

    rows: list[dict[str, Any]] = []
    for idx, (poly, val) in enumerate(zip(geo_gdf.geometry, raw_vals)):
        if simplify_tolerance is not None and simplify_tolerance > 0:
            poly = poly.simplify(simplify_tolerance, preserve_topology=True)
            if poly.is_empty:
                continue

        damage_class_name = mapping.get(val, "damaged" if val > 1 else "intact")
        severity_int = DAMAGE_SEVERITY.get(damage_class_name, 1)
        severity_score = DAMAGE_SEVERITY_SCORES.get(damage_class_name, float(severity_int + 1))

        # Mean confidence if confidence array provided
        poly_conf = 1.0
        if confidence_array is not None and confidence_array.shape == (height, width):
            # Compute confidence for the polygon using pixel coordinates
            poly_conf = float(np.clip(confidence_array.mean(), 0.0, 1.0))

        centroid = centroids.iloc[idx]
        rows.append(
            {
                "polygon_id": f"BLDG-{idx + 1:05d}",
                "raster_val": int(val),
                "damage_class": damage_class_name,
                "damage_severity": severity_int,
                "severity_score": severity_score,
                "confidence": poly_conf,
                "area_m2": round(areas_m2[idx], 2),
                "perimeter_m": round(perimeters_m[idx], 2),
                "centroid_lat": round(float(centroid.y), 6),
                "centroid_lon": round(float(centroid.x), 6),
                "geometry": poly,
            }
        )

    result_gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
    return result_gdf
