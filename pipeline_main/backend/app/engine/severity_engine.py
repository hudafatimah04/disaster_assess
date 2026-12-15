"""Severity Assessment Engine for Disaster Management System.

Integrates:
  1. Output Processing Pipeline:
     - 2D pixel classification arrays -> Georeferenced building polygons.
     - Overlay onto OpenStreetMap road networks and critical infrastructure.
     - Dynamic road edge traversal weight updates based on proximity to destroyed buildings.
     - Metric grid cell aggregation into rule-based severity zones.
  2. Novel Extracted Variables:
     a. Debris Scatter Buffer (expanding radius + probabilistic road blockages).
     b. Network Isolation Index (graph traversal metric from emergency responder bases).
     c. Socio-Spatial Urgency Multiplier (damage classification * population density).
     d. Infrastructure Criticality Weight (automatic escalation for hospitals & power grids).
     e. Intact-to-Destroyed Ratio (dictating heavy excavation machinery requirements).
"""

from __future__ import annotations

import json
import logging
import math
from typing import Any

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from pyproj import CRS
from shapely.geometry import Point, Polygon, box

from app.gis.polygonizer import convert_pixel_array_to_polygons
from app.gis.population import PopulationDataProvider
from app.routing.road_risk_updater import (
    compute_building_scatter_radius,
    extract_graph_edges_as_gdf,
    update_road_weights_dynamically,
)

logger = logging.getLogger(__name__)

# Severity Zone Tiers
ZONE_CRITICAL = "CRITICAL"
ZONE_HIGH = "HIGH"
ZONE_MEDIUM = "MEDIUM"
ZONE_LOW = "LOW"
ZONE_MINIMAL = "MINIMAL"

ZONE_COLORS = {
    ZONE_CRITICAL: "#b91c1c",  # Deep Red
    ZONE_HIGH: "#ea580c",      # Orange
    ZONE_MEDIUM: "#eab308",    # Yellow
    ZONE_LOW: "#22c55e",       # Green
    ZONE_MINIMAL: "#94a3b8",   # Slate Gray
}

# Criticality weights for infrastructure types
CRITICALITY_MAP = {
    "hospital": 5.0,
    "clinic": 3.8,
    "power": 4.5,
    "substation": 4.5,
    "emergency": 4.5,
    "fire_station": 4.5,
    "police": 3.5,
    "water": 4.0,
    "water_works": 4.0,
    "school": 2.5,
    "shelter": 4.0,
    "other": 2.0,
}

DAMAGE_CLASS_SEVERITY_SCORES = {
    "destroyed": 4.0,
    "major-damage": 3.0,
    "damaged": 2.0,
    "minor-damage": 1.8,
    "intact": 1.0,
    "unclassified": 1.0,
}


class SeverityAssessmentEngine:
    """Production Severity Assessment Engine coordinating spatial intelligence."""

    def __init__(
        self,
        population_provider: PopulationDataProvider | None = None,
        default_cell_size_m: float = 100.0,
        debris_base_radius_m: float = 30.0,
        debris_max_radius_m: float = 100.0,
        debris_blockage_threshold: float = 0.25,
        heavy_excavation_threshold_ratio: float = 0.25,
        heavy_excavation_min_destroyed: int = 2,
    ):
        self.population_provider = population_provider or PopulationDataProvider()
        self.default_cell_size_m = float(default_cell_size_m)
        self.debris_base_radius_m = float(debris_base_radius_m)
        self.debris_max_radius_m = float(debris_max_radius_m)
        self.debris_blockage_threshold = float(debris_blockage_threshold)
        self.heavy_excavation_threshold_ratio = float(heavy_excavation_threshold_ratio)
        self.heavy_excavation_min_destroyed = int(heavy_excavation_min_destroyed)

    def assess_from_pixel_array(
        self,
        pixel_array: np.ndarray,
        bounds: tuple[float, float, float, float],
        router: Any,
        critical_infrastructure: gpd.GeoDataFrame | None = None,
        responder_bases: list[tuple[float, float]] | None = None,
        confidence_array: np.ndarray | None = None,
        cell_size_m: float | None = None,
    ) -> dict[str, Any]:
        """Full end-to-end assessment from a 2D pixel classification array."""
        cell_size = cell_size_m or self.default_cell_size_m

        # 1. Output Processing: Convert 2D pixel array to georeferenced polygons
        damage_gdf = convert_pixel_array_to_polygons(
            pixel_array,
            bounds=bounds,
            confidence_array=confidence_array,
            crs="EPSG:4326",
        )

        return self.assess(
            damage_gdf=damage_gdf,
            router=router,
            bounds=bounds,
            critical_infrastructure=critical_infrastructure,
            responder_bases=responder_bases,
            cell_size_m=cell_size,
        )

    def assess(
        self,
        damage_gdf: gpd.GeoDataFrame,
        router: Any,
        bounds: tuple[float, float, float, float] | None = None,
        critical_infrastructure: gpd.GeoDataFrame | None = None,
        responder_bases: list[tuple[float, float]] | None = None,
        cell_size_m: float | None = None,
    ) -> dict[str, Any]:
        """Run the comprehensive disaster severity assessment pipeline."""
        cell_size = cell_size_m or self.default_cell_size_m

        # Compute map bounds if not provided
        if bounds is None:
            if not damage_gdf.empty:
                tb = damage_gdf.total_bounds
                bounds = (float(tb[0]), float(tb[1]), float(tb[2]), float(tb[3]))
            else:
                bounds = (0.0, 0.0, 0.01, 0.01)

        # Estimate metric UTM CRS
        try:
            metric_crs = damage_gdf.estimate_utm_crs() or CRS.from_user_input("EPSG:3857")
        except Exception:
            metric_crs = CRS.from_user_input("EPSG:3857")

        # 2. Output Processing Pipeline: Update road edge traversal weights dynamically
        blocked_road_count, debris_buffers_gdf = update_road_weights_dynamically(
            router=router,
            damage_gdf=damage_gdf,
            base_radius_m=self.debris_base_radius_m,
            maximum_radius_m=self.debris_max_radius_m,
            blockage_threshold=self.debris_blockage_threshold,
        )

        # 3. Dynamic demographic data: Pull or estimate localized population density
        pop_grid_gdf = self.population_provider.fetch_or_estimate_population_grid(
            bounds=bounds,
            grid_cell_size_m=cell_size,
            buildings_gdf=damage_gdf,
        )

        # 4. Critical infrastructure overlay & identification
        crit_source = critical_infrastructure if critical_infrastructure is not None else getattr(router, "critical_infrastructure", None)
        critical_infra_gdf = self._normalize_critical_infrastructure(crit_source)

        # 5. Network Isolation Index: Graph traversal from responder bases
        isolation_data = self._compute_network_isolation_index(
            router=router,
            grid_gdf=pop_grid_gdf,
            responder_bases=responder_bases,
            critical_infrastructure=critical_infra_gdf,
            metric_crs=metric_crs,
        )

        # 6. Aggregate metrics into localized grid cells and establish Rule-Based Severity Zones
        severity_grid_gdf = self._aggregate_rule_based_severity_zones(
            grid_gdf=pop_grid_gdf,
            damage_gdf=damage_gdf,
            critical_infra_gdf=critical_infra_gdf,
            debris_buffers_gdf=debris_buffers_gdf,
            isolation_data=isolation_data,
            router=router,
            metric_crs=metric_crs,
        )

        # 7. Summary metrics & novel extracted variables roll-up
        assessment_summary = self._compile_assessment_summary(
            damage_gdf=damage_gdf,
            severity_grid_gdf=severity_grid_gdf,
            debris_buffers_gdf=debris_buffers_gdf,
            blocked_road_count=blocked_road_count,
            router=router,
        )

        return {
            "status": "SUCCESS",
            "summary": assessment_summary,
            "bounds": list(bounds),
            "grid_cell_size_m": cell_size,
            "severity_grid_geojson": json.loads(severity_grid_gdf.to_crs(4326).to_json()),
            "debris_buffers_geojson": json.loads(debris_buffers_gdf.to_crs(4326).to_json()),
            "building_polygons_geojson": json.loads(damage_gdf.to_crs(4326).to_json()),
        }

    def _normalize_critical_infrastructure(
        self,
        critical: gpd.GeoDataFrame | None,
    ) -> gpd.GeoDataFrame:
        """Tag critical facilities with standardized criticality weights and types."""
        if critical is None or critical.empty:
            return gpd.GeoDataFrame(
                columns=["facility_id", "category", "criticality_weight", "geometry"],
                crs="EPSG:4326",
            )

        rows = []
        for idx, row in critical.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue

            category = "other"
            # Inspect amenity, power, healthcare, emergency tags
            tags = []
            for tag_key in ("amenity", "power", "healthcare", "emergency", "man_made"):
                val = str(row.get(tag_key, "")).strip().lower()
                if val and val not in {"nan", "none", "<na>"}:
                    tags.append(val)

            combined_str = " ".join(tags)
            if any(k in combined_str for k in ("hospital", "clinic", "doctors", "medical")):
                category = "hospital"
            elif any(k in combined_str for k in ("substation", "generator", "plant", "power", "transformer")):
                category = "power"
            elif any(k in combined_str for k in ("ambulance", "rescue", "fire_station")):
                category = "emergency"
            elif any(k in combined_str for k in ("water_works", "water_tower", "reservoir")):
                category = "water"

            crit_weight = CRITICALITY_MAP.get(category, 2.0)
            facility_id = str(row.get("osmid", row.get("id", f"FAC-{idx}")))

            rows.append({
                "facility_id": facility_id,
                "name": str(row.get("name", category.capitalize())),
                "category": category,
                "criticality_weight": crit_weight,
                "geometry": geom,
            })

        return gpd.GeoDataFrame(rows, geometry="geometry", crs=critical.crs or "EPSG:4326").to_crs("EPSG:4326")

    def _compute_network_isolation_index(
        self,
        router: Any,
        grid_gdf: gpd.GeoDataFrame,
        responder_bases: list[tuple[float, float]] | None,
        critical_infrastructure: gpd.GeoDataFrame,
        metric_crs: CRS,
        reference_distance_m: float = 2000.0,
    ) -> dict[str, dict[str, Any]]:
        """Calculate graph-traversal Network Isolation Index for each grid cell.

        Quantifies how disconnected a specific neighborhood is from emergency responder bases
        along unblocked roads. Unreachable zones receive isolation index 1.0 (Maximum Isolation).
        """
        results: dict[str, dict[str, Any]] = {}
        graph = router.graph
        if graph is None or graph.number_of_nodes() == 0:
            for cell_id in grid_gdf["grid_cell_id"]:
                results[cell_id] = {
                    "isolation_index": 1.0,
                    "isolation_distance_m": math.inf,
                    "isolation_status": "road_graph_unavailable",
                    "nearest_base": None,
                }
            return results

        # Identify emergency responder source nodes
        source_nodes: list[Any] = []
        node_coords = np.array([[data["x"], data["y"]] for _, data in graph.nodes(data=True)])
        node_list = list(graph.nodes())

        def find_nearest_node(lon: float, lat: float) -> Any:
            dists = np.hypot(node_coords[:, 0] - lon, node_coords[:, 1] - lat)
            return node_list[int(np.argmin(dists))]

        if responder_bases:
            for lat, lon in responder_bases:
                source_nodes.append(find_nearest_node(lon, lat))
        else:
            # Derive responder bases from hospitals and emergency facilities
            emergency_facilities = critical_infrastructure[
                critical_infrastructure["category"].isin({"emergency", "hospital"})
            ]
            if not emergency_facilities.empty:
                for pt in emergency_facilities.geometry.representative_point():
                    source_nodes.append(find_nearest_node(pt.x, pt.y))

        # Fallback to periphery nodes if no explicit bases exist
        if not source_nodes:
            # Pick corner boundary nodes as perimeter emergency staging areas
            min_x = min(node_coords[:, 0])
            max_x = max(node_coords[:, 0])
            min_y = min(node_coords[:, 1])
            max_y = max(node_coords[:, 1])
            for lon, lat in ((min_x, min_y), (max_x, min_y), (min_x, max_y), (max_x, max_y)):
                source_nodes.append(find_nearest_node(lon, lat))

        source_nodes = list(set(source_nodes))

        # Safe routing graph excluding blocked edges
        safe_graph = graph.copy()
        if safe_graph.is_multigraph():
            safe_graph.remove_edges_from([
                (u, v, k) for u, v, k, d in graph.edges(keys=True, data=True)
                if d.get("is_blocked", False) or not math.isfinite(float(d.get("adjusted_weight", 1.0)))
            ])
        else:
            safe_graph.remove_edges_from([
                (u, v) for u, v, d in graph.edges(data=True)
                if d.get("is_blocked", False) or not math.isfinite(float(d.get("adjusted_weight", 1.0)))
            ])

        # Multi-source Dijkstra along safe road network
        try:
            dist_map, _ = nx.multi_source_dijkstra(
                safe_graph,
                sources=source_nodes,
                weight="adjusted_weight",
            )
        except Exception as exc:
            logger.warning("Multi-source Dijkstra traversal failed: %s", exc)
            dist_map = {}

        # Map each grid cell centroid to nearest node and retrieve travel distance
        metric_centroids = grid_gdf.to_crs(metric_crs).geometry.centroid
        centroids = gpd.GeoSeries(metric_centroids, crs=metric_crs).to_crs("EPSG:4326")
        for idx, row in grid_gdf.iterrows():
            cell_id = row["grid_cell_id"]
            centroid = centroids.iloc[idx]
            nearest_n = find_nearest_node(centroid.x, centroid.y)
            d = dist_map.get(nearest_n)

            if d is None or not math.isfinite(d):
                # Disconnected / isolated by blocked roads
                results[cell_id] = {
                    "isolation_index": 1.0,
                    "isolation_distance_m": math.inf,
                    "isolation_status": "isolated_unreachable",
                    "nearest_base": "None (cut off by debris)",
                }
            else:
                # Mathematical Isolation Index: d / (d + reference_distance)
                iso_index = float(d / (d + reference_distance_m))
                results[cell_id] = {
                    "isolation_index": round(iso_index, 4),
                    "isolation_distance_m": round(float(d), 1),
                    "isolation_status": "reachable",
                    "nearest_base": f"Node-{nearest_n}",
                }

        return results

    def _aggregate_rule_based_severity_zones(
        self,
        grid_gdf: gpd.GeoDataFrame,
        damage_gdf: gpd.GeoDataFrame,
        critical_infra_gdf: gpd.GeoDataFrame,
        debris_buffers_gdf: gpd.GeoDataFrame,
        isolation_data: dict[str, dict[str, Any]],
        router: Any,
        metric_crs: CRS,
    ) -> gpd.GeoDataFrame:
        """Aggregate spatial metrics within localized grid cells and classify severity zones."""
        grid_metric = grid_gdf.to_crs(metric_crs).copy()
        damage_metric = damage_gdf.to_crs(metric_crs) if not damage_gdf.empty else gpd.GeoDataFrame()
        critical_metric = critical_infra_gdf.to_crs(metric_crs) if not critical_infra_gdf.empty else gpd.GeoDataFrame()
        debris_metric = debris_buffers_gdf.to_crs(metric_crs) if not debris_buffers_gdf.empty else gpd.GeoDataFrame()

        # Spatial indices
        damage_sindex = damage_metric.sindex if not damage_metric.empty else None
        critical_sindex = critical_metric.sindex if not critical_metric.empty else None
        debris_sindex = debris_metric.sindex if not debris_metric.empty else None

        records: list[dict[str, Any]] = []
        for idx, cell_row in grid_metric.iterrows():
            cell_geom = cell_row.geometry
            cell_id = cell_row["grid_cell_id"]
            pop_density = float(cell_row.get("population_density_per_km2", 1000.0))
            est_pop = int(cell_row.get("estimated_cell_population", 10))

            # Query buildings in this cell
            counts = {"intact": 0, "minor-damage": 0, "major-damage": 0, "destroyed": 0, "damaged": 0}
            intersecting_damage_geoms: list[Any] = []
            if damage_sindex is not None:
                bldg_candidates = damage_sindex.query(cell_geom, predicate="intersects")
                for c_pos in bldg_candidates:
                    bldg = damage_metric.iloc[c_pos]
                    if cell_geom.intersects(bldg.geometry):
                        cls_name = bldg.get("damage_class", "damaged")
                        counts[cls_name] = counts.get(cls_name, 0) + 1
                        if cls_name != "intact":
                            intersecting_damage_geoms.append(bldg.geometry)

            total_bldgs = sum(counts.values())
            intact_cnt = counts.get("intact", 0)
            destroyed_cnt = counts.get("destroyed", 0)
            major_cnt = counts.get("major-damage", 0)
            minor_cnt = counts.get("minor-damage", 0) + counts.get("damaged", 0)
            damaged_total = destroyed_cnt + major_cnt + minor_cnt

            # Variable e: Intact-to-Destroyed Ratio & Heavy Excavation Requirement
            if destroyed_cnt > 0:
                intact_to_destroyed_ratio = round(intact_cnt / destroyed_cnt, 2)
                destroyed_ratio = round(destroyed_cnt / max(1, total_bldgs), 2)
            else:
                intact_to_destroyed_ratio = None
                destroyed_ratio = 0.0

            heavy_excavation_needed = (
                destroyed_cnt >= self.heavy_excavation_min_destroyed
                and (
                    destroyed_ratio >= self.heavy_excavation_threshold_ratio
                    or (intact_to_destroyed_ratio is not None and intact_to_destroyed_ratio <= 1.5)
                )
            )

            # Variable d: Infrastructure Criticality Weight & Automatic Escalation Trigger
            max_crit_weight = 1.0
            hospital_hit = False
            power_grid_hit = False
            critical_types_in_cell: set[str] = set()

            if critical_sindex is not None and intersecting_damage_geoms:
                for d_geom in intersecting_damage_geoms:
                    crit_candidates = critical_sindex.query(d_geom, predicate="intersects")
                    for c_pos in crit_candidates:
                        crit_fac = critical_metric.iloc[c_pos]
                        if d_geom.intersects(crit_fac.geometry):
                            cat = crit_fac["category"]
                            w = float(crit_fac["criticality_weight"])
                            max_crit_weight = max(max_crit_weight, w)
                            critical_types_in_cell.add(cat)
                            if cat == "hospital":
                                hospital_hit = True
                            elif cat == "power":
                                power_grid_hit = True

            # Variable c: Socio-Spatial Urgency Multiplier
            # Multiplies damage severity by localized population density
            dominant_damage_score = (
                DAMAGE_CLASS_SEVERITY_SCORES["destroyed"] if destroyed_cnt > 0
                else DAMAGE_CLASS_SEVERITY_SCORES["major-damage"] if major_cnt > 0
                else DAMAGE_CLASS_SEVERITY_SCORES["damaged"] if minor_cnt > 0
                else 1.0
            )
            # Normalized demographic factor: 1.0 at baseline 1000/km2, scales smoothly
            demographic_factor = 1.0 + math.log10(max(1.0, pop_density / 1000.0))
            socio_spatial_urgency = round(dominant_damage_score * demographic_factor, 2)

            # Variable b: Network Isolation Index
            iso_info = isolation_data.get(cell_id, {
                "isolation_index": 0.0,
                "isolation_distance_m": 0.0,
                "isolation_status": "reachable",
            })
            iso_index = iso_info["isolation_index"]
            iso_distance_m = iso_info["isolation_distance_m"]
            iso_status = iso_info["isolation_status"]

            # Variable a: Debris Scatter & road blockage impact in this cell
            has_debris_coverage = False
            if debris_sindex is not None:
                debris_candidates = debris_sindex.query(cell_geom, predicate="intersects")
                has_debris_coverage = len(debris_candidates) > 0

            # -------------------------------------------------------------
            # RULE-BASED SEVERITY ZONE CLASSIFICATION
            # -------------------------------------------------------------
            base_damage_points = (
                (destroyed_cnt * 12.0)
                + (major_cnt * 6.0)
                + (minor_cnt * 2.5)
            )
            composite_severity_score = min(
                100.0,
                base_damage_points
                * demographic_factor
                * (1.0 + 0.6 * iso_index)
                * max(1.0, max_crit_weight / 2.5)
            )
            composite_severity_score = round(composite_severity_score, 1)

            # Rule Decision Logic:
            escalation_reasons: list[str] = []

            # RULE 1: Automatic Escalation for Hospitals and Power Grids
            if hospital_hit or power_grid_hit:
                severity_zone = ZONE_CRITICAL
                facility_label = "hospital" if hospital_hit else "power grid"
                escalation_reasons.append(
                    f"AUTOMATIC ESCALATION: Damage polygon intersects critical {facility_label}."
                )
            # RULE 2: High Collapse + High Population + Isolated
            elif destroyed_cnt >= 2 and pop_density >= 2000.0 and iso_index >= 0.5:
                severity_zone = ZONE_CRITICAL
                escalation_reasons.append(
                    "High building collapse density combined with high population density and road isolation."
                )
            # RULE 3: Score >= 65
            elif composite_severity_score >= 65.0:
                severity_zone = ZONE_CRITICAL
                escalation_reasons.append("Severe cumulative structural and socio-spatial impact score.")
            # RULE 4: Heavy excavation required or major damage with blocked routes
            elif heavy_excavation_needed or composite_severity_score >= 40.0:
                severity_zone = ZONE_HIGH
                if heavy_excavation_needed:
                    escalation_reasons.append(
                        "Heavy excavation machinery required for collapsed structure clearing."
                    )
                else:
                    escalation_reasons.append("High structural damage and urgency in populated zone.")
            # RULE 5: Moderate damage
            elif damaged_total > 0 or composite_severity_score >= 18.0:
                severity_zone = ZONE_MEDIUM
                escalation_reasons.append("Moderate structural damage with viable emergency access.")
            # RULE 6: Minor damage
            elif composite_severity_score >= 5.0 or total_bldgs > 0:
                severity_zone = ZONE_LOW
                escalation_reasons.append("Low structural risk or predominantly intact structures.")
            else:
                severity_zone = ZONE_MINIMAL
                escalation_reasons.append("Minimal or no observed structural damage.")

            records.append({
                "grid_cell_id": cell_id,
                "severity_zone": severity_zone,
                "severity_score": composite_severity_score,
                "severity_color": ZONE_COLORS[severity_zone],
                "escalation_reasons": escalation_reasons,
                "total_buildings": total_bldgs,
                "intact_building_count": intact_cnt,
                "minor_damage_count": minor_cnt,
                "major_damage_count": major_cnt,
                "destroyed_building_count": destroyed_cnt,
                "intact_to_destroyed_ratio": intact_to_destroyed_ratio,
                "destroyed_ratio": destroyed_ratio,
                "heavy_excavation_recommended": heavy_excavation_needed,
                "excavation_guidance": (
                    "Deploy heavy excavators & hydraulic shears: concentrated rubble clearing needed."
                    if heavy_excavation_needed
                    else "Manual search & light rescue tools: fragile intact structures nearby."
                    if damaged_total > 0 and intact_cnt > 0
                    else "Standard patrol / no excavation required."
                ),
                "population_density_per_km2": pop_density,
                "estimated_cell_population": est_pop,
                "socio_spatial_urgency_multiplier": socio_spatial_urgency,
                "infrastructure_criticality_weight": max_crit_weight,
                "critical_facilities_intersected": sorted(critical_types_in_cell),
                "hospital_intersected": hospital_hit,
                "power_grid_intersected": power_grid_hit,
                "network_isolation_index": iso_index,
                "isolation_distance_m": iso_distance_m if math.isfinite(iso_distance_m) else None,
                "isolation_status": iso_status,
                "has_debris_scatter_buffer": has_debris_coverage,
                "geometry": cell_geom,
            })

        out_gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=metric_crs)
        return out_gdf.to_crs("EPSG:4326")

    def _compile_assessment_summary(
        self,
        damage_gdf: gpd.GeoDataFrame,
        severity_grid_gdf: gpd.GeoDataFrame,
        debris_buffers_gdf: gpd.GeoDataFrame,
        blocked_road_count: int,
        router: Any,
    ) -> dict[str, Any]:
        """Compile executive summary statistics across the active disaster area."""
        zone_counts = severity_grid_gdf["severity_zone"].value_counts().to_dict()
        critical_cells = int(zone_counts.get(ZONE_CRITICAL, 0))
        high_cells = int(zone_counts.get(ZONE_HIGH, 0))
        heavy_excavation_cells = int(severity_grid_gdf["heavy_excavation_recommended"].sum())
        total_pop_at_risk = int(
            severity_grid_gdf[
                severity_grid_gdf["severity_zone"].isin([ZONE_CRITICAL, ZONE_HIGH])
            ]["estimated_cell_population"].sum()
        )

        hospitals_hit = int(severity_grid_gdf["hospital_intersected"].sum())
        power_hit = int(severity_grid_gdf["power_grid_intersected"].sum())

        return {
            "total_grid_cells_assessed": len(severity_grid_gdf),
            "critical_severity_zones": critical_cells,
            "high_severity_zones": high_cells,
            "moderate_severity_zones": int(zone_counts.get(ZONE_MEDIUM, 0)),
            "low_severity_zones": int(zone_counts.get(ZONE_LOW, 0)),
            "minimal_severity_zones": int(zone_counts.get(ZONE_MINIMAL, 0)),
            "total_structures_classified": len(damage_gdf),
            "destroyed_structures_count": int(damage_gdf["damage_class"].eq("destroyed").sum()) if "damage_class" in damage_gdf else 0,
            "debris_scatter_zones_generated": len(debris_buffers_gdf),
            "blocked_road_segments": blocked_road_count,
            "heavy_excavation_zones_count": heavy_excavation_cells,
            "estimated_population_in_hazard_zones": total_pop_at_risk,
            "critical_hospitals_impacted": hospitals_hit,
            "critical_power_grids_impacted": power_hit,
            "average_network_isolation_index": round(
                float(severity_grid_gdf["network_isolation_index"].mean()), 3
            ) if not severity_grid_gdf.empty else 0.0,
            "priority_recommendation": (
                "EMERGENCY PRIORITY: Critical infrastructure impacted or severe population isolation detected."
                if critical_cells > 0
                else "TACTICAL PRIORITY: Deploy heavy excavation and clear blocked access corridors."
                if high_cells > 0
                else "STABLE: Standard monitoring and reconnaissance patrols."
            ),
        }
