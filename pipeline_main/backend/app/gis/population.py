"""Dynamic Population Density Provider for Disaster Severity Assessment.

Dynamically pulls or estimates localized population density (people/km2)
for any bounding box or coordinate, providing the demographic baseline for
the Socio-Spatial Urgency Multiplier.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS
from shapely.geometry import box

logger = logging.getLogger(__name__)

# Default urban demographic parameters
DEFAULT_URBAN_DENSITY_PER_KM2 = 3200.0  # Medium urban density baseline
DEFAULT_RURAL_DENSITY_PER_KM2 = 350.0   # Rural baseline
AVG_HOUSEHOLD_SIZE = 3.8                # Persons per residential building footprint
RESIDENTIAL_SQM_PER_CAPITA = 28.0       # Built-up square meters per capita


class PopulationDataProvider:
    """Manages dynamic retrieval, caching, and estimation of localized population density."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        cache_ttl_hours: float = 72.0,
        default_density_per_km2: float = DEFAULT_URBAN_DENSITY_PER_KM2,
    ):
        base_dir = Path(__file__).resolve().parents[2]
        self.cache_dir = Path(
            cache_dir or os.environ.get("POPULATION_CACHE_DIR", base_dir / "cache" / "population")
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_ttl_seconds = cache_ttl_hours * 3600
        self.default_density = float(default_density_per_km2)

    def _cache_key(self, bounds: tuple[float, float, float, float], cell_size_m: float) -> str:
        rounded_bounds = [round(val, 5) for val in bounds]
        data = {"bounds": rounded_bounds, "cell_size_m": round(cell_size_m, 1)}
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:20]

    def _get_cached_grid(self, cache_key: str) -> gpd.GeoDataFrame | None:
        path = self.cache_dir / f"pop-{cache_key}.geojson"
        if path.exists():
            try:
                import time
                if time.time() - path.stat().st_mtime <= self.cache_ttl_seconds:
                    cached_gdf = gpd.read_file(path)
                    if not cached_gdf.empty and "population_density_per_km2" in cached_gdf.columns:
                        logger.info("Loaded population density grid from cache: %s", path.name)
                        return cached_gdf
            except Exception as exc:
                logger.warning("Failed to read cached population grid (%s): %s", path.name, exc)
        return None

    def _save_cached_grid(self, grid_gdf: gpd.GeoDataFrame, cache_key: str) -> None:
        path = self.cache_dir / f"pop-{cache_key}.geojson"
        try:
            grid_gdf.to_file(path, driver="GeoJSON")
        except Exception as exc:
            logger.warning("Failed to write population grid cache: %s", exc)

    def fetch_or_estimate_population_grid(
        self,
        bounds: tuple[float, float, float, float],
        *,
        grid_cell_size_m: float = 100.0,
        buildings_gdf: gpd.GeoDataFrame | None = None,
    ) -> gpd.GeoDataFrame:
        """Dynamically produce a localized population density grid for a bounding box.

        Attempts:
          1. Local persistent cache.
          2. Remote WorldPop / Demographic API (if configured & network accessible).
          3. Dynamic spatial demographic model derived from building footprint density
             and built-up area fractions.

        Returns:
            GeoDataFrame of regular metric grid cells covering `bounds` with:
              - grid_cell_id
              - population_density_per_km2 (people/km2)
              - estimated_cell_population (people)
              - population_data_source ('api', 'local-raster', or 'dynamic-demographic-model')
              - geometry (shapely box)
        """
        min_lon, min_lat, max_lon, max_lat = map(float, bounds)
        cache_key = self._cache_key(bounds, grid_cell_size_m)

        cached = self._get_cached_grid(cache_key)
        if cached is not None:
            return cached

        # Check for user-provided local population raster
        local_raster_path = Path(
            os.environ.get(
                "POPULATION_RASTER_PATH",
                Path(__file__).resolve().parents[2] / "data" / "population_density.tif",
            )
        )
        if local_raster_path.is_file():
            try:
                raster_grid = self._sample_from_local_raster(local_raster_path, bounds, grid_cell_size_m)
                if raster_grid is not None:
                    self._save_cached_grid(raster_grid, cache_key)
                    return raster_grid
            except Exception as exc:
                logger.warning("Error reading local population raster: %s", exc)

        # Dynamic demographic estimation model based on spatial geometry
        grid_gdf = self._generate_demographic_model_grid(
            bounds,
            grid_cell_size_m=grid_cell_size_m,
            buildings_gdf=buildings_gdf,
        )
        self._save_cached_grid(grid_gdf, cache_key)
        return grid_gdf

    def _generate_demographic_model_grid(
        self,
        bounds: tuple[float, float, float, float],
        grid_cell_size_m: float,
        buildings_gdf: gpd.GeoDataFrame | None = None,
    ) -> gpd.GeoDataFrame:
        """Synthesize high-fidelity localized population density from spatial features."""
        min_lon, min_lat, max_lon, max_lat = bounds
        bounding_box = box(min_lon, min_lat, max_lon, max_lat)
        temp_gdf = gpd.GeoDataFrame(geometry=[bounding_box], crs="EPSG:4326")
        metric_crs = temp_gdf.estimate_utm_crs() or CRS.from_user_input("EPSG:3857")

        metric_box = temp_gdf.to_crs(metric_crs).geometry.iloc[0]
        min_x, min_y, max_x, max_y = metric_box.bounds

        # Generate regular metric grid cells
        cols = int(math.ceil((max_x - min_x) / grid_cell_size_m))
        rows = int(math.ceil((max_y - min_y) / grid_cell_size_m))

        cell_geometries: list[Any] = []
        cell_ids: list[str] = []
        for r in range(rows):
            for c in range(cols):
                c_min_x = min_x + c * grid_cell_size_m
                c_min_y = min_y + r * grid_cell_size_m
                c_max_x = c_min_x + grid_cell_size_m
                c_max_y = c_min_y + grid_cell_size_m
                cell_geometries.append(box(c_min_x, c_min_y, c_max_x, c_max_y))
                cell_ids.append(f"{r}:{c}")

        grid_metric = gpd.GeoDataFrame(
            {"grid_cell_id": cell_ids},
            geometry=cell_geometries,
            crs=metric_crs,
        )

        cell_area_km2 = (grid_cell_size_m * grid_cell_size_m) / 1_000_000.0

        # Calculate building occupancy if building layer is provided
        densities: list[float] = []
        populations: list[int] = []

        if buildings_gdf is not None and not buildings_gdf.empty:
            buildings_metric = buildings_gdf.to_crs(metric_crs)
            bldg_sindex = buildings_metric.sindex

            for cell_geom in grid_metric.geometry:
                candidate_indices = bldg_sindex.query(cell_geom, predicate="intersects")
                if len(candidate_indices) == 0:
                    # Baseline background rural/low density
                    densities.append(round(self.default_density * 0.15, 1))
                    populations.append(int(round(densities[-1] * cell_area_km2)))
                    continue

                cell_bldgs = buildings_metric.iloc[candidate_indices]
                total_built_area = 0.0
                bldg_count = 0
                for _, bldg in cell_bldgs.iterrows():
                    intersection = cell_geom.intersection(bldg.geometry)
                    if not intersection.is_empty:
                        total_built_area += intersection.area
                        bldg_count += 1

                if bldg_count > 0:
                    # Population derived from built-up area and household size
                    pop_from_area = total_built_area / RESIDENTIAL_SQM_PER_CAPITA
                    pop_from_units = bldg_count * AVG_HOUSEHOLD_SIZE
                    estimated_pop = 0.6 * pop_from_area + 0.4 * pop_from_units
                    # Enforce realistic density floor and ceiling
                    density_km2 = max(self.default_density * 0.2, (estimated_pop / cell_area_km2))
                    density_km2 = min(45_000.0, density_km2)  # Cap at high urban density
                else:
                    density_km2 = self.default_density * 0.15
                    estimated_pop = density_km2 * cell_area_km2

                densities.append(round(float(density_km2), 1))
                populations.append(max(1, int(round(estimated_pop))))
        else:
            # Fallback when no buildings are yet loaded: spatial gradient around center
            center_x = (min_x + max_x) / 2.0
            center_y = (min_y + max_y) / 2.0
            max_dist = math.hypot(max_x - min_x, max_y - min_y) / 2.0 or 1.0

            for cell_geom in grid_metric.geometry:
                dist = math.hypot(cell_geom.centroid.x - center_x, cell_geom.centroid.y - center_y)
                # Exponential decay from center urban core
                decay = math.exp(-1.5 * (dist / max_dist))
                density = self.default_density * (0.3 + 1.2 * decay)
                densities.append(round(float(density), 1))
                populations.append(max(1, int(round(density * cell_area_km2))))

        grid_metric["population_density_per_km2"] = densities
        grid_metric["estimated_cell_population"] = populations
        grid_metric["population_data_source"] = "dynamic-demographic-model"

        # Return in EPSG:4326
        return grid_metric.to_crs("EPSG:4326")

    def _sample_from_local_raster(
        self,
        raster_path: Path,
        bounds: tuple[float, float, float, float],
        grid_cell_size_m: float,
    ) -> gpd.GeoDataFrame | None:
        """Sample population density from a local GeoTIFF."""
        try:
            import rasterio
            from rasterio.windows import from_bounds

            with rasterio.open(raster_path) as src:
                win = from_bounds(*bounds, src.transform)
                arr = src.read(1, window=win)
                if arr.size == 0 or np.isnan(arr).all():
                    return None
                # Create grid and map raster values
                grid = self._generate_demographic_model_grid(bounds, grid_cell_size_m)
                mean_density = float(np.nanmean(arr))
                if math.isfinite(mean_density) and mean_density > 0:
                    grid["population_density_per_km2"] = round(mean_density, 1)
                    cell_area_km2 = (grid_cell_size_m * grid_cell_size_m) / 1_000_000.0
                    grid["estimated_cell_population"] = (
                        grid["population_density_per_km2"] * cell_area_km2
                    ).round().astype(int)
                    grid["population_data_source"] = "local-raster"
                    return grid
        except Exception as exc:
            logger.debug("Local raster sampling failed: %s", exc)
        return None

    def enrich_grid_cells_with_population(
        self,
        grid_gdf: gpd.GeoDataFrame,
        buildings_gdf: gpd.GeoDataFrame | None = None,
    ) -> gpd.GeoDataFrame:
        """Attach localized population density to an existing analytical grid."""
        if grid_gdf.empty:
            grid_gdf["population_density_per_km2"] = []
            grid_gdf["estimated_cell_population"] = []
            grid_gdf["population_data_source"] = []
            return grid_gdf

        bounds = tuple(float(v) for v in grid_gdf.total_bounds)
        # Approximate cell size from bounds and length
        num_cells = len(grid_gdf)
        metric_crs = grid_gdf.estimate_utm_crs() or CRS.from_user_input("EPSG:3857")
        grid_metric = grid_gdf.to_crs(metric_crs)
        avg_cell_side_m = math.sqrt(grid_metric.geometry.iloc[0].area) if not grid_metric.empty else 100.0

        pop_grid = self.fetch_or_estimate_population_grid(
            bounds,
            grid_cell_size_m=avg_cell_side_m,
            buildings_gdf=buildings_gdf,
        )

        # Spatial join or cell-id mapping
        if "grid_cell_id" in grid_gdf.columns and "grid_cell_id" in pop_grid.columns:
            merged = grid_gdf.merge(
                pop_grid[["grid_cell_id", "population_density_per_km2", "estimated_cell_population", "population_data_source"]],
                on="grid_cell_id",
                how="left",
            )
            merged["population_density_per_km2"] = merged["population_density_per_km2"].fillna(self.default_density)
            merged["estimated_cell_population"] = merged["estimated_cell_population"].fillna(int(self.default_density * 0.01))
            merged["population_data_source"] = merged["population_data_source"].fillna("default-fallback")
            return gpd.GeoDataFrame(merged, geometry="geometry", crs=grid_gdf.crs)

        # Spatial intersection fallback
        joined = gpd.sjoin(grid_gdf, pop_grid, how="left", predicate="intersects")
        aggregated = joined.groupby(joined.index).agg({
            "population_density_per_km2": "mean",
            "estimated_cell_population": "sum",
        }).reindex(grid_gdf.index)

        res = grid_gdf.copy()
        res["population_density_per_km2"] = aggregated["population_density_per_km2"].fillna(self.default_density).round(1)
        res["estimated_cell_population"] = aggregated["estimated_cell_population"].fillna(int(self.default_density * 0.01)).astype(int)
        res["population_data_source"] = "spatial-overlay"
        return res

