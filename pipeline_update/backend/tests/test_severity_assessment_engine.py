"""Comprehensive Unit and Integration Tests for the Severity Assessment Engine.

Validates:
  1. Output Processing Pipeline:
     - 2D pixel classification arrays to georeferenced polygons.
     - Spatial intersection with OpenStreetMap roads & critical infrastructure.
     - Dynamic road edge traversal weight updates based on proximity to destroyed buildings.
     - Localized grid cell aggregation and rule-based severity zone classification.
  2. Novel Extracted Variables:
     a. Debris Scatter Buffer.
     b. Network Isolation Index.
     c. Socio-Spatial Urgency Multiplier.
     d. Infrastructure Criticality Weight (automatic escalation for hospitals & power grids).
     e. Intact-to-Destroyed Ratio (heavy excavation machinery dictation).
"""

import math
import unittest

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point, Polygon, box

from app.engine.severity_engine import (
    ZONE_CRITICAL,
    ZONE_HIGH,
    ZONE_LOW,
    ZONE_MEDIUM,
    ZONE_MINIMAL,
    SeverityAssessmentEngine,
)
from app.gis.polygonizer import (
    convert_pixel_array_to_polygons,
)
from app.gis.population import PopulationDataProvider
from app.gis.spatial_analytics import (
    compute_debris_scatter,
    compute_network_isolation,
    compute_socio_spatial_urgency,
)
from app.routing.road_risk_updater import (
    compute_building_scatter_radius,
    update_road_weights_dynamically,
)


class MockDisasterRouter:
    """Mock router representing an emergency driving network."""

    def __init__(self, crs="EPSG:4326"):
        self.graph = nx.MultiDiGraph(crs=crs)
        # Create a 4-node linear street corridor
        # Node 1 (Responder Base) -> Node 2 -> Node 3 -> Node 4
        self.graph.add_node(1, x=77.500, y=12.930)
        self.graph.add_node(2, x=77.502, y=12.930)
        self.graph.add_node(3, x=77.504, y=12.930)
        self.graph.add_node(4, x=77.506, y=12.930)

        self.graph.add_edge(1, 2, key=0, length=200.0, travel_time=18.0,
                            geometry=LineString([(77.500, 12.930), (77.502, 12.930)]))
        self.graph.add_edge(2, 3, key=0, length=200.0, travel_time=18.0,
                            geometry=LineString([(77.502, 12.930), (77.504, 12.930)]))
        self.graph.add_edge(3, 4, key=0, length=200.0, travel_time=18.0,
                            geometry=LineString([(77.504, 12.930), (77.506, 12.930)]))


class SeverityAssessmentEngineTests(unittest.TestCase):
    """Test suite for the Severity Assessment Engine and novel extracted variables."""

    def setUp(self):
        self.bounds = (77.500, 12.928, 77.506, 12.932)
        self.router = MockDisasterRouter()
        self.engine = SeverityAssessmentEngine(default_cell_size_m=100.0)

    # =========================================================================
    # 1. Output Processing Pipeline Tests
    # =========================================================================

    def test_2d_pixel_array_to_georeferenced_polygons(self):
        """Converts model's 2D pixel classification array into georeferenced polygons."""
        # 40x40 pixel patch
        arr = np.zeros((40, 40), dtype=np.uint8)
        arr[5:15, 5:15] = 1   # intact building
        arr[20:30, 20:30] = 4 # destroyed building

        gdf = convert_pixel_array_to_polygons(
            arr,
            bounds=self.bounds,
            crs="EPSG:4326",
            min_area_pixels=2,
        )

        self.assertGreaterEqual(len(gdf), 2)
        self.assertIn("damage_class", gdf.columns)
        self.assertIn("damage_severity", gdf.columns)
        self.assertIn("area_m2", gdf.columns)
        self.assertIn("centroid_lat", gdf.columns)
        self.assertIn("centroid_lon", gdf.columns)

        classes = set(gdf["damage_class"])
        self.assertIn("intact", classes)
        self.assertIn("destroyed", classes)

        destroyed_poly = gdf[gdf["damage_class"] == "destroyed"].iloc[0]
        self.assertEqual(destroyed_poly["damage_severity"], 3)
        self.assertGreater(destroyed_poly["area_m2"], 0)

    def test_dynamic_road_weight_updates_from_proximity(self):
        """Road edge traversal weights update dynamically based on proximity to destroyed buildings."""
        # Building directly next to road edge (2, 3)
        damage_gdf = gpd.GeoDataFrame({
            "damage_class": ["destroyed"],
            "height_m": [25.0],
        }, geometry=[box(77.5028, 12.9298, 77.5032, 12.9302)], crs="EPSG:4326")

        blocked_count, debris_buffers = update_road_weights_dynamically(
            self.router,
            damage_gdf,
            base_radius_m=30.0,
            blockage_threshold=0.25,
        )

        self.assertGreater(blocked_count, 0)
        self.assertEqual(len(debris_buffers), 1)

        # Check edge (2, 3) which is in close proximity to destroyed building
        edge_data = self.router.graph[2][3][0]
        self.assertTrue(edge_data["is_blocked"])
        self.assertEqual(edge_data["risk_level"], "blocked")
        self.assertEqual(edge_data["adjusted_weight"], math.inf)

    # =========================================================================
    # 2. Novel Extracted Variables Tests
    # =========================================================================

    def test_variable_a_debris_scatter_buffer(self):
        """Variable a: Expanding radius outward from collapsed structure with probabilistic blockage."""
        bldg = pd.Series({"height_m": 40.0})
        # Radius scales as sqrt(height / 10.0) -> sqrt(4) = 2.0 * base(30) = 60.0
        radius = compute_building_scatter_radius(bldg, base_radius_m=30.0, default_height_m=10.0)
        self.assertAlmostEqual(radius, 60.0, places=1)

        destroyed = gpd.GeoDataFrame(
            {"building_id": ["bldg-1"], "height_m": [40.0]},
            geometry=[box(77.500, 12.930, 77.5005, 12.9305)],
            crs="EPSG:4326",
        )
        roads = gpd.GeoDataFrame(
            {"road_id": ["near-corridor", "far-corridor"]},
            geometry=[
                LineString([(77.500, 12.9306), (77.501, 12.9306)]), # Close
                LineString([(77.500, 12.9400), (77.501, 12.9400)]), # Distant
            ],
            crs="EPSG:4326",
        )

        enriched_roads, debris_buffers = compute_debris_scatter(
            destroyed,
            roads,
            base_radius_m=30.0,
            default_height_m=10.0,
            probability_threshold=0.25,
        )

        self.assertEqual(len(debris_buffers), 1)
        self.assertTrue(enriched_roads.iloc[0]["debris_blocked_probabilistically"])
        self.assertFalse(enriched_roads.iloc[1]["debris_blocked_probabilistically"])
        self.assertGreater(enriched_roads.iloc[0]["debris_blockage_probability"], 0.25)

    def test_variable_b_network_isolation_index(self):
        """Variable b: Graph traversal metric quantifying neighborhood disconnection."""
        graph = nx.MultiDiGraph(crs="EPSG:4326")
        # Responder base at Node 1
        graph.add_node(1, x=77.500, y=12.930)
        graph.add_node(2, x=77.502, y=12.930)
        graph.add_node(3, x=77.504, y=12.930)

        graph.add_edge(1, 2, key=0, length=200.0, is_blocked=False)
        graph.add_edge(2, 1, key=0, length=200.0, is_blocked=False)
        # Block access to Node 3
        graph.add_edge(2, 3, key=0, length=200.0, is_blocked=True)
        graph.add_edge(3, 2, key=0, length=200.0, is_blocked=True)

        targets = gpd.GeoDataFrame(
            {"id": ["reachable_house", "isolated_neighborhood"]},
            geometry=[Point(77.502, 12.930), Point(77.504, 12.930)],
            crs="EPSG:4326",
        )
        responder_bases = gpd.GeoDataFrame(
            {"osmid": ["BASE_1"]},
            geometry=[Point(77.500, 12.930)],
            crs="EPSG:4326",
        )

        iso_gdf = compute_network_isolation(
            targets,
            responder_bases,
            graph,
            reference_distance_m=1000.0,
        )

        # Reachable house should have isolation index = d / (d + ref) = 200 / 1200 ~ 0.166
        self.assertEqual(iso_gdf.iloc[0]["isolation_status"], "reachable")
        self.assertAlmostEqual(iso_gdf.iloc[0]["isolation_index"], 200.0 / 1200.0, places=2)

        # Isolated neighborhood behind blocked road must have isolation index 1.0 (cut off)
        self.assertEqual(iso_gdf.iloc[1]["isolation_status"], "unreachable")
        self.assertEqual(iso_gdf.iloc[1]["isolation_index"], 1.0)

    def test_variable_c_socio_spatial_urgency_multiplier(self):
        """Variable c: Multiplies AI damage classification by underlying localized population density."""
        buildings = gpd.GeoDataFrame({
            "damage_class": ["destroyed", "destroyed", "intact"],
        }, geometry=[Point(77.5, 12.9), Point(77.51, 12.9), Point(77.52, 12.9)], crs="EPSG:4326")

        # Dense urban (8000/km2) vs Rural (400/km2)
        densities = pd.Series([8000.0, 400.0, 8000.0])
        urgency_gdf = compute_socio_spatial_urgency(buildings, densities, baseline_density_per_km2=1000.0)

        # Destroyed in dense urban zone must have significantly higher urgency than destroyed in rural
        urban_destroyed_urgency = urgency_gdf.iloc[0]["socio_spatial_urgency"]
        rural_destroyed_urgency = urgency_gdf.iloc[1]["socio_spatial_urgency"]

        self.assertGreater(urban_destroyed_urgency, rural_destroyed_urgency)
        # Destroyed building in dense zone has higher score than intact building in same dense zone
        self.assertGreater(urban_destroyed_urgency, urgency_gdf.iloc[2]["socio_spatial_urgency"])

    def test_variable_d_infrastructure_criticality_automatic_escalation(self):
        """Variable d: Automatically escalates grid cell severity if damage intersects hospitals or power grids."""
        # Damaged building polygon intersecting a hospital
        damage_gdf = gpd.GeoDataFrame({
            "damage_class": ["major-damage"],
            "area_m2": [300.0],
        }, geometry=[box(77.502, 12.9295, 77.503, 12.9305)], crs="EPSG:4326")

        hospital = gpd.GeoDataFrame({
            "name": ["Trauma Center Hospital"],
            "amenity": ["hospital"],
        }, geometry=[Point(77.5025, 12.9300)], crs="EPSG:4326")

        results = self.engine.assess(
            damage_gdf=damage_gdf,
            router=self.router,
            bounds=self.bounds,
            critical_infrastructure=hospital,
            cell_size_m=100.0,
        )

        grid_features = results["severity_grid_geojson"]["features"]
        # Find cell intersecting hospital
        hospital_cells = [
            f for f in grid_features
            if f["properties"]["hospital_intersected"]
        ]

        self.assertGreater(len(hospital_cells), 0)
        # Automatic escalation must flag cell as CRITICAL
        for cell in hospital_cells:
            self.assertEqual(cell["properties"]["severity_zone"], ZONE_CRITICAL)
            self.assertTrue(any("AUTOMATIC ESCALATION" in reason for reason in cell["properties"]["escalation_reasons"]))

    def test_variable_e_intact_to_destroyed_ratio_dictates_machinery(self):
        """Variable e: Intact-to-Destroyed Ratio dictates heavy excavation machinery requirement."""
        # Cell A: High collapse concentration (0 intact, 4 destroyed) -> Excavator REQUIRED
        damage_heavy = gpd.GeoDataFrame({
            "damage_class": ["destroyed"] * 4,
        }, geometry=[
            box(77.5011, 12.9291, 77.5013, 12.9293),
            box(77.5014, 12.9291, 77.5016, 12.9293),
            box(77.5011, 12.9294, 77.5013, 12.9296),
            box(77.5014, 12.9294, 77.5016, 12.9296),
        ], crs="EPSG:4326")

        results_heavy = self.engine.assess(
            damage_gdf=damage_heavy,
            router=self.router,
            bounds=self.bounds,
            cell_size_m=100.0,
        )

        grid_heavy = results_heavy["severity_grid_geojson"]["features"]
        collapsed_cells = [f for f in grid_heavy if f["properties"]["destroyed_building_count"] >= 3]
        self.assertGreater(len(collapsed_cells), 0)
        self.assertTrue(collapsed_cells[0]["properties"]["heavy_excavation_recommended"])
        self.assertIn("excavators", collapsed_cells[0]["properties"]["excavation_guidance"].lower())

    # =========================================================================
    # 3. Dynamic Population Data Provider Tests
    # =========================================================================

    def test_dynamic_population_data_provider_grid(self):
        """Dynamic population provider fetches or estimates density grid for any bbox."""
        provider = PopulationDataProvider()
        pop_grid = provider.fetch_or_estimate_population_grid(
            self.bounds,
            grid_cell_size_m=100.0,
        )

        self.assertFalse(pop_grid.empty)
        self.assertIn("population_density_per_km2", pop_grid.columns)
        self.assertIn("estimated_cell_population", pop_grid.columns)

        mean_density = pop_grid["population_density_per_km2"].mean()
        self.assertGreater(mean_density, 0)
        total_pop = pop_grid["estimated_cell_population"].sum()
        self.assertGreater(total_pop, 0)


if __name__ == "__main__":
    unittest.main()
