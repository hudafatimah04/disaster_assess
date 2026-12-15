"""Dynamic Road Traversal Weight and Proximity Risk Engine.

Dynamically updates routing graph edge weights based on spatial proximity
to destroyed building polygons, debris scatter buffers, and damage severity.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from pyproj import CRS
from shapely.geometry import LineString, Point, Polygon

logger = logging.getLogger(__name__)

# Severity hierarchy for proximity impedance
DAMAGE_WEIGHTS: dict[str, float] = {
    "destroyed": 4.0,
    "major-damage": 2.5,
    "damaged": 1.5,
    "minor-damage": 1.2,
    "intact": 0.0,
}


def compute_building_scatter_radius(
    building_row: pd.Series,
    *,
    base_radius_m: float = 30.0,
    default_height_m: float = 10.0,
    maximum_radius_m: float = 100.0,
    reference_area_m2: float = 100.0,
) -> float:
    """Compute calculated spatial radius expanding outward from a collapsed structure."""
    # Check volume first
    for vol_key in ("volume_m3", "building_volume", "volume"):
        val = building_row.get(vol_key)
        try:
            if val is not None and float(val) > 0:
                scale = (float(val) / (math.pi * default_height_m**3 / 4.0)) ** (1.0 / 3.0)
                return min(maximum_radius_m, max(base_radius_m, base_radius_m * scale))
        except (ValueError, TypeError):
            pass

    # Check height
    for height_key in ("height_m", "building_height", "height"):
        val = building_row.get(height_key)
        try:
            if val is not None and float(val) > 0:
                scale = math.sqrt(float(val) / default_height_m)
                return min(maximum_radius_m, max(base_radius_m, base_radius_m * scale))
        except (ValueError, TypeError):
            pass

    # Check footprint area
    geom = building_row.get("geometry")
    if geom is not None and hasattr(geom, "area") and geom.area > 0:
        area = float(geom.area)
        # If in geographic coords (small degree), approximate degrees to m2 or use metric
        if area < 0.01:
            # roughly 1 deg ~ 111,000m
            area_m2 = area * (111_000.0 ** 2)
        else:
            area_m2 = area
        scale = math.sqrt(area_m2 / reference_area_m2)
        return min(maximum_radius_m, max(base_radius_m, base_radius_m * scale))

    return base_radius_m


def extract_graph_edges_as_gdf(graph: nx.Graph) -> gpd.GeoDataFrame:
    """Extract road graph edges as a metric GeoDataFrame with robust fallback."""
    try:
        import osmnx as ox
        edge_gdf = ox.graph_to_gdfs(graph, nodes=False, fill_edge_geometry=True)
        graph_crs = edge_gdf.crs or graph.graph.get("crs", "EPSG:4326")
        return edge_gdf.set_crs(graph_crs, allow_override=True)
    except Exception:
        pass

    # Fallback without osmnx
    records = []
    graph_crs = graph.graph.get("crs", "EPSG:4326")
    for u, v, key, data in graph.edges(keys=True, data=True) if graph.is_multigraph() else (
        (u, v, 0, d) for u, v, d in graph.edges(data=True)
    ):
        geom = data.get("geometry")
        if geom is None:
            u_node = graph.nodes[u]
            v_node = graph.nodes[v]
            geom = LineString([(float(u_node["x"]), float(u_node["y"])), (float(v_node["x"]), float(v_node["y"]))])

        record = {
            "u": u,
            "v": v,
            "key": key,
            "length": float(data.get("length", geom.length)),
            "geometry": geom,
        }
        records.append(record)

    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=graph_crs)
    gdf.index = pd.MultiIndex.from_tuples([(r["u"], r["v"], r["key"]) for r in records], names=["u", "v", "key"])
    return gdf


def update_road_weights_dynamically(
    router: Any,
    damage_gdf: gpd.GeoDataFrame,
    *,
    base_radius_m: float = 30.0,
    maximum_radius_m: float = 100.0,
    blockage_threshold: float = 0.25,
    penalty_scale: float = 6.0,
    hard_block_destroyed_intersection: bool = True,
) -> tuple[int, gpd.GeoDataFrame]:
    """Dynamically update road edge traversal weights in routing graph.

    Applies:
      1. Calculated Debris Scatter Buffers from collapsed structures.
      2. Distance-decay blockage probability on adjacent roads.
      3. Dynamic impedance multipliers on edges within proximity zones.
      4. Hard blockage on roads with direct structural debris or probability >= threshold.

    Returns:
      (blocked_edge_count, debris_buffers_gdf)
    """
    if damage_gdf.empty:
        return 0, gpd.GeoDataFrame(columns=["source_id", "scatter_radius_m", "geometry"], crs="EPSG:4326")

    graph = router.graph
    edge_gdf = extract_graph_edges_as_gdf(graph)
    if edge_gdf.empty:
        return 0, gpd.GeoDataFrame(columns=["source_id", "scatter_radius_m", "geometry"], crs="EPSG:4326")

    # Project to metric UTM CRS for accurate distance and buffer calculations
    try:
        metric_crs = damage_gdf.estimate_utm_crs() or edge_gdf.estimate_utm_crs() or CRS.from_user_input("EPSG:3857")
    except Exception:
        metric_crs = CRS.from_user_input("EPSG:3857")

    edges_metric = edge_gdf.to_crs(metric_crs)
    damage_metric = damage_gdf.to_crs(metric_crs)

    # Initialize all edges to low risk baseline
    for u, v, key, data in graph.edges(keys=True, data=True) if graph.is_multigraph() else (
        (u, v, 0, d) for u, v, d in graph.edges(data=True)
    ):
        base_weight = float(data.get("base_weight", data.get("travel_time", data.get("length", 1.0))))
        data["base_weight"] = base_weight
        data["adjusted_weight"] = base_weight
        data["risk_multiplier"] = 1.0
        data["risk_level"] = "low"
        data["is_blocked"] = False
        data["debris_blockage_probability"] = 0.0
        data["nearest_damage_distance_m"] = math.inf
        data["nearest_damage_class"] = None

    destroyed_mask = damage_metric["damage_class"] == "destroyed"
    destroyed_bldgs = damage_metric[destroyed_mask]

    # If no explicitly classified destroyed buildings, check major-damage or generic damaged
    if destroyed_bldgs.empty:
        major_mask = damage_metric["damage_class"].isin({"major-damage", "damaged"})
        destroyed_bldgs = damage_metric[major_mask]

    debris_buffer_rows: list[dict[str, Any]] = []
    blocked_edges: set[tuple[Any, Any, Any]] = set()

    # 1. Compute Debris Scatter Buffers & Probabilistic Road Impedance
    if not destroyed_bldgs.empty:
        edge_sindex = edges_metric.sindex

        for bldg_idx, bldg_row in destroyed_bldgs.iterrows():
            geom = bldg_row.geometry
            if geom is None or geom.is_empty:
                continue

            radius_m = compute_building_scatter_radius(
                bldg_row,
                base_radius_m=base_radius_m,
                maximum_radius_m=maximum_radius_m,
            )
            debris_buffer_geom = geom.buffer(radius_m)
            bldg_id = str(bldg_row.get("polygon_id", bldg_row.get("id", bldg_idx)))

            debris_buffer_rows.append({
                "source_id": bldg_id,
                "scatter_radius_m": radius_m,
                "geometry": debris_buffer_geom,
            })

            # Search envelope for road edges influenced by debris
            search_radius_m = radius_m * 2.5
            search_zone = geom.buffer(search_radius_m)

            candidate_edge_indices = edge_sindex.query(search_zone, predicate="intersects")
            for edge_pos in candidate_edge_indices:
                edge_row = edges_metric.iloc[edge_pos]
                edge_idx = edges_metric.index[edge_pos]
                u, v, key = edge_idx if len(edge_idx) == 3 else (edge_idx[0], edge_idx[1], 0)

                dist_m = float(edge_row.geometry.distance(geom))
                prob = math.exp(-dist_m / max(1.0, radius_m))

                edge_data = graph[u][v][key] if graph.is_multigraph() else graph[u][v]
                # Keep highest blockage probability
                if prob > edge_data.get("debris_blockage_probability", 0.0):
                    edge_data["debris_blockage_probability"] = round(prob, 4)
                    edge_data["nearest_damage_distance_m"] = round(dist_m, 2)
                    edge_data["nearest_damage_class"] = "destroyed"

                # Check for blockage
                if hard_block_destroyed_intersection and dist_m <= 0.0:
                    edge_data["is_blocked"] = True
                    edge_data["adjusted_weight"] = math.inf
                    edge_data["risk_level"] = "blocked"
                    edge_data["risk_multiplier"] = math.inf
                    blocked_edges.add((u, v, key))
                elif prob >= blockage_threshold:
                    edge_data["is_blocked"] = True
                    edge_data["adjusted_weight"] = math.inf
                    edge_data["risk_level"] = "blocked"
                    edge_data["risk_multiplier"] = math.inf
                    blocked_edges.add((u, v, key))
                elif not edge_data.get("is_blocked", False):
                    # Proportional weight adjustment (slowdown penalty)
                    penalty = 1.0 + (penalty_scale * prob)
                    base_wt = edge_data["base_weight"]
                    edge_data["risk_multiplier"] = max(edge_data.get("risk_multiplier", 1.0), round(penalty, 2))
                    edge_data["adjusted_weight"] = base_wt * edge_data["risk_multiplier"]
                    edge_data["risk_level"] = "high" if prob > 0.12 else "moderate"

    # 2. General Proximity Impedance for other damage classes (minor, major)
    other_damage = damage_metric[~destroyed_mask]
    if not other_damage.empty and not edges_metric.empty:
        other_sindex = edges_metric.sindex
        for _, row in other_damage.iterrows():
            damage_cls = row.get("damage_class", "damaged")
            weight_bonus = DAMAGE_WEIGHTS.get(damage_cls, 1.0)
            if weight_bonus <= 0:
                continue

            buff_m = 15.0 if damage_cls == "major-damage" else 8.0
            inf_zone = row.geometry.buffer(buff_m)
            candidates = other_sindex.query(inf_zone, predicate="intersects")
            for pos in candidates:
                edge_idx = edges_metric.index[pos]
                u, v, key = edge_idx if len(edge_idx) == 3 else (edge_idx[0], edge_idx[1], 0)
                edge_data = graph[u][v][key] if graph.is_multigraph() else graph[u][v]
                if not edge_data.get("is_blocked", False):
                    curr_mult = edge_data.get("risk_multiplier", 1.0)
                    new_mult = max(curr_mult, 1.0 + (weight_bonus * 0.4))
                    edge_data["risk_multiplier"] = round(new_mult, 2)
                    edge_data["adjusted_weight"] = edge_data["base_weight"] * edge_data["risk_multiplier"]
                    if edge_data["risk_level"] == "low":
                        edge_data["risk_level"] = "moderate"

    debris_gdf = gpd.GeoDataFrame(
        debris_buffer_rows,
        columns=["source_id", "scatter_radius_m", "geometry"],
        geometry="geometry",
        crs=metric_crs,
    ).to_crs("EPSG:4326")

    logger.info(
        "Updated road traversal weights: %d blocked edges, %d debris buffers generated.",
        len(blocked_edges),
        len(debris_gdf),
    )
    return len(blocked_edges), debris_gdf

