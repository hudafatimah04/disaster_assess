import unittest

import geopandas as gpd
import networkx as nx
from shapely.geometry import LineString, Polygon

from app.routers.api import get_map_geojson, init_state
from app.routing.router import DisasterRouter
from app.routing.spatial_integration import apply_risk_aware_penalties


class DisasterRouterTests(unittest.TestCase):
    def make_router(self):
        router = DisasterRouter.__new__(DisasterRouter)
        router.graph = nx.MultiDiGraph(crs="EPSG:4326")
        router.graph.add_node(1, x=90.0, y=26.0)
        router.graph.add_node(2, x=90.001, y=26.0)
        router.graph.add_node(3, x=90.002, y=26.0)
        return router


    def test_route_uses_safe_parallel_edge_geometry(self):
        router = self.make_router()
        router.graph.add_edge(
            1,
            2,
            key=0,
            adjusted_weight=1.0,
            is_blocked=True,
            geometry=LineString([(90.0, 26.0), (90.001, 26.0)]),
        )
        router.graph.add_edge(
            1,
            2,
            key=1,
            adjusted_weight=5.0,
            is_blocked=False,
            geometry=LineString([(90.0, 26.0), (90.0005, 26.0002), (90.001, 26.0)]),
        )
        router.graph.add_edge(
            2,
            3,
            key=0,
            adjusted_weight=1.0,
            is_blocked=False,
            geometry=LineString([(90.001, 26.0), (90.0015, 26.0001), (90.002, 26.0)]),
        )

        route = router.calculate_route([26.0, 90.0], [26.0, 90.002])

        self.assertEqual(route["status"], "SUCCESS")
        self.assertIn([90.0005, 26.0002], route["geometry"]["coordinates"])
        self.assertIn([90.0015, 26.0001], route["geometry"]["coordinates"])

    def test_route_fails_when_all_road_segments_are_blocked(self):
        router = self.make_router()
        router.graph.add_edge(
            1,
            2,
            key=0,
            adjusted_weight=float("inf"),
            is_blocked=True,
            geometry=LineString([(90.0, 26.0), (90.001, 26.0)]),
        )

        route = router.calculate_route([26.0, 90.0], [26.0, 90.001])

        self.assertEqual(route["status"], "FAILED")
        self.assertIn("safe path", route["reason"].lower())

    def test_route_excludes_infinite_weight_edges_without_blocked_flag(self):
        router = self.make_router()
        router.graph.add_edge(
            1,
            2,
            key=0,
            length=100.0,
            adjusted_weight=float("inf"),
            is_blocked=False,
            geometry=LineString([(90.0, 26.0), (90.001, 26.0)]),
        )

        route = router.calculate_route([26.0, 90.0], [26.0, 90.001])

        self.assertEqual(route["status"], "FAILED")

    def test_damage_intersections_block_roads_in_metric_crs(self):
        router = self.make_router()
        router.graph.add_edge(
            1,
            2,
            key=0,
            length=100.0,
            geometry=LineString([(90.0, 26.0), (90.001, 26.0)]),
        )
        router.graph.add_node(4, x=90.002, y=26.0)
        router.graph.add_edge(
            2,
            4,
            key=0,
            length=100.0,
            geometry=LineString([(90.001, 26.0), (90.002, 26.0)]),
        )
        damage = gpd.GeoDataFrame(
            {"damage_class": ["damaged"]},
            geometry=[Polygon([(90.00045, 25.99995), (90.00055, 25.99995), (90.00055, 26.00005), (90.00045, 26.00005)])],
            crs="EPSG:4326",
        )

        affected_count = apply_risk_aware_penalties(router, damage)

        self.assertEqual(affected_count, 1)
        self.assertTrue(router.graph[1][2][0]["is_blocked"])
        self.assertFalse(router.graph[2][4][0]["is_blocked"])

    def test_map_geojson_exports_buildings_and_geographic_road_lines(self):
        router = self.make_router()
        router.graph.add_edge(
            1,
            2,
            key=0,
            length=100.0,
            is_blocked=False,
            risk_level="low",
            geometry=LineString([(90.0, 26.0), (90.001, 26.0)]),
        )
        footprints = gpd.GeoDataFrame(
            {"damage_class": ["damaged"]},
            geometry=[Polygon([(90.0, 26.0), (90.001, 26.0), (90.001, 26.001), (90.0, 26.001)])],
            crs="EPSG:4326",
        )
        init_state(router, footprints, [26.0, 90.0], footprints)

        features = get_map_geojson()["features"]
        building = next(feature for feature in features if feature["properties"]["type"] == "building")
        road = next(feature for feature in features if feature["properties"]["type"] == "road")

        self.assertEqual(building["properties"]["damage_class"], "damaged")
        self.assertEqual(road["geometry"]["type"], "LineString")
        self.assertEqual(list(road["geometry"]["coordinates"][0]), [90.0, 26.0])


if __name__ == "__main__":
    unittest.main()
