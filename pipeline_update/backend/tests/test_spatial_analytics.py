import json
import unittest

import networkx as nx
import pandas as pd

import geopandas as gpd
from shapely.geometry import LineString, Point, box

from app.routers.api import get_enriched_map, init_state
from app.gis.spatial_analytics import (
    aggregate_damage_grid,
    apply_infrastructure_criticality,
    compute_debris_scatter,
    compute_network_isolation,
)


class SpatialAnalyticsTests(unittest.TestCase):
    def test_debris_radius_scales_with_building_height_and_marks_nearby_roads(self):
        destroyed = gpd.GeoDataFrame(
            {"building_id": ["destroyed-1"], "height_m": [40.0]},
            geometry=[box(500000, 2900000, 500010, 2900010)],
            crs="EPSG:32646",
        )
        roads = gpd.GeoDataFrame(
            {"road_id": ["near", "far"]},
            geometry=[
                LineString([(500010, 2900020), (500030, 2900020)]),
                LineString([(500010, 2900100), (500030, 2900100)]),
            ],
            crs="EPSG:32646",
        )

        enriched_roads, debris_buffers = compute_debris_scatter(
            destroyed,
            roads,
            base_radius_m=30,
            default_height_m=10,
            probability_threshold=0.25,
        )

        self.assertAlmostEqual(debris_buffers.iloc[0]["scatter_radius_m"], 60.0)
        self.assertTrue(enriched_roads.iloc[0]["debris_blocked_probabilistically"])
        self.assertFalse(enriched_roads.iloc[1]["debris_blocked_probabilistically"])
        self.assertGreater(enriched_roads.iloc[0]["debris_blockage_probability"], 0.25)

    def test_critical_infrastructure_scales_building_and_road_weights(self):
        buildings = gpd.GeoDataFrame(
            {"damage_class": ["destroyed"]},
            geometry=[box(500020, 2900000, 500030, 2900010)],
            crs="EPSG:32646",
        )
        roads = gpd.GeoDataFrame(
            {"road_id": ["near"]},
            geometry=[LineString([(500020, 2900020), (500030, 2900020)])],
            crs="EPSG:32646",
        )
        critical = gpd.GeoDataFrame(
            {"amenity": ["hospital"]},
            geometry=[Point(500000, 2900000)],
            crs="EPSG:32646",
        )

        enriched_buildings, enriched_roads = apply_infrastructure_criticality(
            buildings,
            roads,
            critical,
            point_influence_radius_m=100,
        )

        self.assertEqual(enriched_buildings.iloc[0]["criticality_weight"], 5.0)
        self.assertEqual(enriched_buildings.iloc[0]["severity_multiplier"], 15.0)
        self.assertEqual(enriched_roads.iloc[0]["criticality_weight"], 5.0)
        self.assertIn("hospital", enriched_buildings.iloc[0]["critical_infrastructure_types"])

    def test_isolation_uses_directed_safe_network_distance_to_critical_site(self):
        graph = nx.MultiDiGraph(crs="EPSG:32646")
        for node, x in ((1, 500000), (2, 500100), (3, 500300)):
            graph.add_node(node, x=x, y=2900000)
        graph.add_edge(1, 2, key=0, length=100.0)
        graph.add_edge(2, 3, key=0, length=200.0)
        targets = gpd.GeoDataFrame(
            {"id": ["residence"]},
            geometry=[Point(500000, 2900000)],
            crs="EPSG:32646",
        )
        critical = gpd.GeoDataFrame(
            {"osmid": [9001]},
            geometry=[Point(500300, 2900000)],
            crs="EPSG:32646",
        )

        enriched = compute_network_isolation(targets, critical, graph)

        self.assertEqual(enriched.iloc[0]["isolation_distance_m"], 300.0)
        self.assertEqual(enriched.iloc[0]["nearest_critical_node"], "9001")
        self.assertEqual(enriched.iloc[0]["isolation_status"], "reachable")

    def test_isolation_respects_blocked_road_segments(self):
        graph = nx.MultiDiGraph(crs="EPSG:32646")
        for node, x in ((1, 500000), (2, 500100), (3, 500300), (4, 500000), (5, 500300)):
            graph.add_node(node, x=x, y=2900000 + (100 if node in {4, 5} else 0))
        graph.add_edge(1, 2, key=0, length=100.0, is_blocked=True)
        graph.add_edge(2, 3, key=0, length=200.0)
        graph.add_edge(1, 4, key=0, length=150.0)
        graph.add_edge(4, 5, key=0, length=150.0)
        targets = gpd.GeoDataFrame(geometry=[Point(500000, 2900000)], crs="EPSG:32646")
        critical = gpd.GeoDataFrame(
            {"osmid": ["safe-zone"]},
            geometry=[Point(500300, 2900100)],
            crs="EPSG:32646",
        )

        enriched = compute_network_isolation(targets, critical, graph)

        self.assertEqual(enriched.iloc[0]["isolation_distance_m"], 300.0)
        self.assertEqual(enriched.iloc[0]["isolation_status"], "reachable")

    def test_grid_computes_intact_destroyed_ratio_and_machinery_flag(self):
        buildings = gpd.GeoDataFrame(
            {"damage_class": ["intact", "intact", "destroyed", "destroyed", "intact"]},
            geometry=[
                box(500010, 2900010, 500020, 2900020),
                box(500030, 2900010, 500040, 2900020),
                box(500050, 2900010, 500060, 2900020),
                box(500070, 2900010, 500080, 2900020),
                box(500210, 2900010, 500220, 2900020),
            ],
            crs="EPSG:32646",
        )

        grid, enriched = aggregate_damage_grid(
            buildings,
            cell_size_m=100,
            heavy_excavation_destroyed_ratio=0.5,
            minimum_destroyed_buildings=2,
        )

        populated_cell = enriched.iloc[0]
        self.assertEqual(populated_cell["intact_to_destroyed_ratio"], 1.0)
        self.assertTrue(populated_cell["heavy_excavation_recommended"])
        untouched_cell = enriched.iloc[-1]
        self.assertTrue(pd.isna(untouched_cell["intact_to_destroyed_ratio"]))
        self.assertFalse(untouched_cell["heavy_excavation_recommended"])
        self.assertEqual(len(grid), 2)

    def test_enriched_geojson_endpoint_contains_analytics_layers_and_properties(self):
        graph = nx.MultiDiGraph(crs="EPSG:32646")
        graph.add_node(1, x=500000, y=2900000)
        graph.add_node(2, x=500100, y=2900000)
        graph.add_edge(
            1,
            2,
            key=0,
            length=100.0,
            geometry=LineString([(500000, 2900000), (500100, 2900000)]),
            is_blocked=False,
            risk_level="low",
        )
        router = type("Router", (), {"graph": graph})()
        buildings = gpd.GeoDataFrame(
            {
                "building_id": ["intact-1", "destroyed-1"],
                "damage_class": ["intact", "destroyed"],
                "height_m": [10.0, 20.0],
            },
            geometry=[
                box(500010, 2900010, 500020, 2900020),
                box(500030, 2900010, 500040, 2900020),
            ],
            crs="EPSG:32646",
        )
        critical = gpd.GeoDataFrame(
            {"osmid": ["hospital-1"], "amenity": ["hospital"]},
            geometry=[Point(500100, 2900000)],
            crs="EPSG:32646",
        )
        init_state(router, buildings, [26.0, 90.0], buildings, critical)

        response = get_enriched_map(30.0, 0.25, 100.0, 0.25, 1)

        self.assertEqual(response["type"], "FeatureCollection")
        feature_types = {feature["properties"]["type"] for feature in response["features"]}
        self.assertEqual(feature_types, {"building", "road", "debris_buffer", "analytics_grid"})
        destroyed = next(
            feature
            for feature in response["features"]
            if feature["properties"]["type"] == "building"
            and feature["properties"]["damage_class"] == "destroyed"
        )
        self.assertIn("isolation_index", destroyed["properties"])
        self.assertIn("intact_to_destroyed_ratio", destroyed["properties"])
        road = next(
            feature for feature in response["features"] if feature["properties"]["type"] == "road"
        )
        self.assertIn("debris_blockage_probability", road["properties"])
        self.assertTrue(
            destroyed["properties"]["data_availability"]["critical_infrastructure"]
        )
        json.dumps(response, allow_nan=False)

    def test_zero_debris_threshold_flags_all_roads_with_nonzero_probability(self):
        destroyed = gpd.GeoDataFrame(
            geometry=[box(500000, 2900000, 500010, 2900010)],
            crs="EPSG:32646",
        )
        roads = gpd.GeoDataFrame(
            geometry=[LineString([(501000, 2900000), (501010, 2900000)])],
            crs="EPSG:32646",
        )

        enriched, buffers = compute_debris_scatter(
            destroyed,
            roads,
            probability_threshold=0.0,
        )

        self.assertTrue(enriched.iloc[0]["debris_blocked_probabilistically"])
        self.assertGreater(enriched.iloc[0]["debris_blockage_probability"], 0.0)
        self.assertAlmostEqual(buffers.iloc[0]["scatter_radius_m"], 30.0)


if __name__ == "__main__":
    unittest.main()
