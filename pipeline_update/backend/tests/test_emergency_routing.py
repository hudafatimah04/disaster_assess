import unittest

import geopandas as gpd
import networkx as nx
from fastapi import HTTPException
from shapely.geometry import Point

from app.routers.api import (
    NearestHospitalRequest,
    SosDispatchRequest,
    dispatch_sos_mission,
    init_state,
    route_to_nearest_hospital,
)


class FakeRouter:
    def __init__(self, route_results):
        self.graph = nx.MultiDiGraph(crs="EPSG:4326")
        self.graph.add_edge(1, 2, key=0, length=100.0, is_blocked=True, adjusted_weight=float("inf"))
        self.route_results = route_results
        self.calls = []

    def calculate_route(self, origin, destination):
        self.calls.append((origin, destination))
        return self.route_results(destination)


class EmergencyRoutingEndpointTests(unittest.TestCase):
    def setUp(self):
        self.facilities = gpd.GeoDataFrame(
            {
                "osmid": [101, 202, 303],
                "name": ["Far Hospital", "Nearest Shelter", "Clinic"],
                "amenity": ["hospital", "shelter", "clinic"],
            },
            geometry=[
                Point(90.002, 26.0),
                Point(90.001, 26.0),
                Point(90.0005, 26.0),
            ],
            crs="EPSG:4326",
        )

    def test_nearest_hospital_selects_nearest_reachable_hospital_or_shelter(self):
        def route_result(destination):
            if destination[1] > 90.0015:
                return {"status": "FAILED", "reason": "Blocked"}
            distance = (90.0015 - destination[1]) * 100000
            return {
                "status": "SUCCESS",
                "distance_m": distance,
                "route_cost": distance * 1.2,
                "nodes_count": 4,
                "geometry": {"type": "LineString", "coordinates": [[90.0, 26.0], [destination[1], destination[0]]]},
            }

        router = FakeRouter(route_result)
        init_state(router, None, [26.0, 90.0], None, self.facilities)

        response = route_to_nearest_hospital(
            NearestHospitalRequest(current_location=(26.0, 90.0))
        )

        self.assertEqual(response["status"], "SUCCESS")
        self.assertEqual(response["facility"]["name"], "Nearest Shelter")
        self.assertEqual(response["facility"]["type"], "shelter")
        self.assertEqual(response["unreachable_facilities"], 1)
        self.assertEqual(response["geometry"]["type"], "LineString")
        self.assertEqual(response["blocked_road_segments"], 1)

    def test_nearest_hospital_returns_isolation_when_every_facility_is_unreachable(self):
        router = FakeRouter(lambda destination: {"status": "FAILED", "reason": "No safe path"})
        init_state(router, None, [26.0, 90.0], None, self.facilities)

        response = route_to_nearest_hospital(
            NearestHospitalRequest(current_location=(26.0, 90.0))
        )

        self.assertEqual(response["status"], "CRITICAL_ISOLATION")
        self.assertEqual(response["facilities_considered"], 3)
        self.assertEqual(response["unreachable_facilities"], 3)

    def test_sos_dispatch_routes_from_responder_to_victim(self):
        router = FakeRouter(
            lambda destination: {
                "status": "SUCCESS",
                "distance_m": 720.0,
                "route_cost": 850.0,
                "nodes_count": 6,
                "geometry": {"type": "LineString", "coordinates": [[90.0, 26.0], [90.01, 26.01]]},
            }
        )
        init_state(router, None, [26.0, 90.0])
        request = SosDispatchRequest(
            responder_base=(26.0, 90.0),
            victim_location=(26.01, 90.01),
        )

        response = dispatch_sos_mission(request)

        self.assertEqual(router.calls, [([26.0, 90.0], [26.01, 90.01])])
        self.assertEqual(response["status"], "ROUTE_READY")
        self.assertEqual(response["distance_m"], 720.0)
        self.assertIsNotNone(response["geometry"])

    def test_sos_dispatch_returns_critical_isolation_without_safe_route(self):
        router = FakeRouter(lambda destination: {"status": "FAILED", "reason": "No safe path found"})
        init_state(router, None, [26.0, 90.0])

        response = dispatch_sos_mission(
            SosDispatchRequest(
                responder_base=(26.0, 90.0),
                victim_location=(26.01, 90.01),
            )
        )

        self.assertEqual(response["status"], "CRITICAL_ISOLATION")
        self.assertIsNone(response["geometry"])
        self.assertIn("No safe path", response["route_reason"])

    def test_coordinate_validation_rejects_out_of_range_latitude(self):
        with self.assertRaises(ValueError):
            NearestHospitalRequest(current_location=(91.0, 90.0))

    def test_no_hospital_or_shelter_data_is_reported_as_unavailable(self):
        router = FakeRouter(lambda destination: {"status": "FAILED", "reason": "No path"})
        empty_facilities = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
        init_state(router, None, [26.0, 90.0], None, empty_facilities)

        with self.assertRaises(HTTPException) as raised:
            route_to_nearest_hospital(
                NearestHospitalRequest(current_location=(26.0, 90.0))
            )
        self.assertIn("No hospital or shelter destinations", raised.exception.detail)


if __name__ == "__main__":
    unittest.main()
