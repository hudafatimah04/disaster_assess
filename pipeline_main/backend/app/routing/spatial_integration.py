"""Spatial risk integration for the disaster routing graph."""

from __future__ import annotations

import geopandas as gpd

from app.routing.road_risk_updater import update_road_weights_dynamically

HARD_BLOCK_CLASSES = {"damaged", "minor-damage", "major-damage", "destroyed"}


def apply_risk_aware_penalties(
    router,
    damage_gdf: gpd.GeoDataFrame,
    buffer_meters: float = 15.0,
    base_radius_m: float = 30.0,
    maximum_radius_m: float = 100.0,
    blockage_threshold: float = 0.25,
) -> int:
    """Update road edge traversal weights dynamically based on proximity to destroyed buildings.

    Applies:
      1. Calculated Debris Scatter Buffers expanding outward from collapsed structures.
      2. Distance-decay blockage probability on adjacent road edges.
      3. Proportional travel time / length impedance penalties on edges in proximity.
      4. Hard blockage on road segments directly covered by rubble or exceeding threshold.

    Returns:
      Number of blocked or penalized road segments.
    """
    if damage_gdf.crs is None:
        raise ValueError("Damage polygons must declare their coordinate reference system.")

    blocked_count, _ = update_road_weights_dynamically(
        router=router,
        damage_gdf=damage_gdf,
        base_radius_m=base_radius_m,
        maximum_radius_m=maximum_radius_m,
        blockage_threshold=blockage_threshold,
    )
    return blocked_count
