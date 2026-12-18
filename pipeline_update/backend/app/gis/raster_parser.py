"""Raster parsing and building footprint classification utilities."""

from __future__ import annotations

import logging
from typing import Any

import geopandas as gpd
import numpy as np

from app.gis.polygonizer import (
    DAMAGE_CLASSES,
    DAMAGE_SEVERITY,
    convert_pixel_array_to_polygons,
)

logger = logging.getLogger(__name__)


MASKED_CLASS_VALUES = {0, 99}


def summarize_raster_mask_coverage(tif_path: str) -> dict[str, Any]:
    """Return total pixel count and masked (class 99 / nodata) percentage for a GeoTIFF."""
    raster_tags: dict[str, str] = {}
    try:
        import rasterio

        with rasterio.open(tif_path) as src:
            band = src.read(1, masked=True)
            mask_arr = np.ma.getmaskarray(band)
            data_arr = np.asarray(band.data)
            masked_count = int(np.count_nonzero((data_arr == 99) | (mask_arr & (data_arr != 0))))
            total_count = int(data_arr.size)
            raster_tags = {str(k): str(v) for k, v in (src.tags() or {}).items()}
    except ImportError:
        from PIL import Image

        with Image.open(tif_path) as pil_img:
            arr = np.asarray(pil_img)
            masked_count = int(np.count_nonzero(arr == 99))
            total_count = int(arr.size)

    pct = round(100.0 * masked_count / total_count, 4) if total_count > 0 else 0.0
    return {
        "total_pixels": total_count,
        "masked_pixels": masked_count,
        "cloud_obscured_percent": pct,
        "tags": raster_tags,
    }


def parse_damage_geotiff(tif_path: str) -> gpd.GeoDataFrame:
    """Convert supported damage classes in a GeoTIFF to geographic polygons.

    Tries rasterio first, falling back to PIL/cv2 and contour polygonization
    if rasterio is not available. Pixel value 99 (`Masked`) is treated as
    unobserved/masked alongside 0 (`Background`).
    """
    try:
        import rasterio
        from rasterio.features import shapes

        with rasterio.open(tif_path) as src:
            image = src.read(1, masked=True)
            valid_pixels = image.compressed()
            unsupported = set(map(int, set(valid_pixels))) - set(DAMAGE_CLASSES) - MASKED_CLASS_VALUES
            if unsupported:
                raise ValueError(f"Unsupported damage class value(s) in TIFF: {sorted(unsupported)}")

            if src.crs is None:
                raise ValueError(f"Damage raster has no coordinate reference system: {tif_path}")

            features = [
                {"properties": {"raster_val": int(value)}, "geometry": geometry}
                for geometry, value in shapes(
                    image.filled(0),
                    mask=~np.ma.getmaskarray(image),
                    transform=src.transform,
                )
                if int(value) in DAMAGE_CLASSES
            ]
            if not features:
                raise ValueError("No damage classes found in TIFF.")

            damage_gdf = gpd.GeoDataFrame.from_features(features, crs=src.crs)
            damage_gdf["damage_class"] = damage_gdf["raster_val"].map(DAMAGE_CLASSES)
            return damage_gdf.to_crs(4326)

    except ImportError:
        logger.info("rasterio not available; reading TIFF with PIL/cv2 fallback.")
        from PIL import Image

        with Image.open(tif_path) as pil_img:
            arr = np.array(pil_img)
            # Try to read ModelPixelScaleTag (33550) and ModelTiepointTag (33922)
            tags = getattr(pil_img, "tag_v2", {})
            pixel_scale = tags.get(33550)
            tiepoint = tags.get(33922)

        if pixel_scale and tiepoint and len(pixel_scale) >= 2 and len(tiepoint) >= 5:
            ox, oy = float(tiepoint[3]), float(tiepoint[4])
            sx, sy = float(pixel_scale[0]), float(pixel_scale[1])
            h, w = arr.shape
            min_x, max_x = ox, ox + w * sx
            min_y, max_y = oy - h * sy, oy
            # Default to UTM 46N (EPSG:32646) if coordinates match Goalpara or UTM scale
            crs = "EPSG:32646" if ox > 1000.0 else "EPSG:4326"
            damage_utm = convert_pixel_array_to_polygons(arr, bounds=(min_x, min_y, max_x, max_y), crs=crs)
            return damage_utm.to_crs(4326)

        # Fallback bounding box
        default_bounds = (77.498, 12.928, 77.502, 12.932)
        return convert_pixel_array_to_polygons(arr, bounds=default_bounds)


def classify_building_footprints(
    buildings_path: str,
    damage_gdf: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Assign each building its dominant intersecting raster damage class."""
    buildings = gpd.read_file(buildings_path)
    if buildings.crs is None:
        raise ValueError(f"Building footprints have no coordinate reference system: {buildings_path}")

    buildings = buildings.to_crs(4326).reset_index(drop=True)
    metric_crs = buildings.estimate_utm_crs()
    if metric_crs is None:
        raise ValueError("Unable to determine a metric CRS for building damage classification.")

    buildings_metric = buildings.to_crs(metric_crs)
    damage_metric = damage_gdf.to_crs(metric_crs).reset_index(drop=True)
    damage_index = damage_metric.sindex

    classes = []
    for building in buildings_metric.geometry:
        intersections = {}
        candidate_indices = damage_index.query(building, predicate="intersects")
        for candidate_index in candidate_indices:
            damage_polygon = damage_metric.geometry.iloc[candidate_index]
            overlap_area = building.intersection(damage_polygon).area
            if overlap_area <= 0:
                continue
            damage_class = damage_metric.iloc[candidate_index]["damage_class"]
            intersections[damage_class] = intersections.get(damage_class, 0.0) + overlap_area

        if intersections:
            classes.append(
                max(
                    intersections,
                    key=lambda damage_class: (
                        intersections[damage_class],
                        DAMAGE_SEVERITY.get(damage_class, 0),
                    ),
                )
            )
        else:
            classes.append("unclassified")

    buildings["damage_class"] = classes
    return buildings


__all__ = [
    "DAMAGE_CLASSES",
    "DAMAGE_SEVERITY",
    "parse_damage_geotiff",
    "classify_building_footprints",
    "convert_pixel_array_to_polygons",
]
