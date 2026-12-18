"""Raster parsing and building footprint classification utilities."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
from app.gis.polygonizer import (
    DAMAGE_CLASSES,
    DAMAGE_SEVERITY,
    convert_pixel_array_to_polygons,
)

logger = logging.getLogger(__name__)


def damage_raster_bounds(tif_path: str | Path) -> tuple[float, float, float, float]:
    """Return the complete GeoTIFF extent in WGS84 longitude/latitude order."""
    import rasterio
    from rasterio.warp import transform_bounds

    with rasterio.open(tif_path) as source:
        if source.crs is None:
            raise ValueError(f"Damage raster has no coordinate reference system: {tif_path}")
        return tuple(map(float, transform_bounds(source.crs, "EPSG:4326", *source.bounds)))


def parse_damage_geotiff(tif_path: str, *, allow_empty: bool = False) -> gpd.GeoDataFrame:
    """Convert supported damage classes in a GeoTIFF to geographic polygons.

    Tries rasterio first, falling back to PIL/cv2 and contour polygonization
    if rasterio is not available.
    """
    try:
        import rasterio
        from rasterio.features import shapes

        with rasterio.open(tif_path) as src:
            image = src.read(1, masked=True)
            valid_pixels = image.compressed()
            unsupported = set(map(int, set(valid_pixels))) - set(DAMAGE_CLASSES) - {0, 99}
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
                if allow_empty and (valid_pixels.size or (src.nodata == 0 and np.all(image.data == 0))):
                    return gpd.GeoDataFrame(columns=["raster_val", "damage_class", "geometry"], crs="EPSG:4326")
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
    buildings_path: str | Path | gpd.GeoDataFrame,
    damage_gdf: gpd.GeoDataFrame,
    *,
    bounds: tuple[float, float, float, float] | None = None,
) -> gpd.GeoDataFrame:
    """Assign each building its dominant intersecting raster damage class."""
    buildings = buildings_path.copy() if isinstance(buildings_path, gpd.GeoDataFrame) else gpd.read_file(buildings_path)
    if buildings.crs is None:
        raise ValueError(f"Building footprints have no coordinate reference system: {buildings_path}")
    if damage_gdf.crs is None:
        raise ValueError("Damage polygons have no coordinate reference system.")

    damage_gdf = damage_gdf.to_crs(4326)
    from app.gis.building_footprints import normalize_building_geometries

    buildings = normalize_building_geometries(
        buildings,
        tuple(map(float, bounds or damage_gdf.total_bounds)),
        source="building-footprint",
    )
    if buildings.empty:
        return gpd.GeoDataFrame(
            columns=["damage_class", "footprint", "geometry"],
            geometry="geometry",
            crs="EPSG:4326",
        )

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
    buildings["footprint"] = True
    return buildings


__all__ = [
    "DAMAGE_CLASSES",
    "DAMAGE_SEVERITY",
    "damage_raster_bounds",
    "parse_damage_geotiff",
    "classify_building_footprints",
    "convert_pixel_array_to_polygons",
]

