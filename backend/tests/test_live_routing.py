import unittest

from live_routing import calculate_safe_route


def road(coordinates, *, risk="low", blocked=False, adjusted_weight=None):
    properties = {"kind": "road", "risk_level": risk, "is_blocked": blocked}
    if adjusted_weight is not None:
        properties["adjusted_weight"] = adjusted_weight
    return {
        "type": "Feature",
        "properties": properties,
        "geometry": {"type": "LineString", "coordinates": coordinates},
    }


class SafeRoutingTests(unittest.TestCase):
    def setUp(self):
        self.bbox = [0.0, 0.0, 0.02, 0.02]

    def test_route_avoids_blocked_road(self):
        map_data = {
            "bbox": self.bbox,
            "features": [
                road([[0.001, 0.001], [0.009, 0.001]], blocked=True),
                road([[0.001, 0.001], [0.001, 0.005]]),
                road([[0.001, 0.005], [0.009, 0.005]]),
                road([[0.009, 0.005], [0.009, 0.001]]),
            ],
        }

        result = calculate_safe_route(map_data, [0.001, 0.001], [0.009, 0.001])

        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["road_segments"], 3)
        self.assertNotIn([0.009, 0.001], result["geometry"]["coordinates"][1:-1])
        self.assertTrue(result["blocked_edges_excluded"])

    def test_risk_weighting_prefers_lower_risk_detour(self):
        map_data = {
            "bbox": self.bbox,
            "features": [
                road([[0.001, 0.001], [0.009, 0.001]], risk="high"),
                road([[0.001, 0.001], [0.001, 0.005]]),
                road([[0.001, 0.005], [0.009, 0.005]]),
                road([[0.009, 0.005], [0.009, 0.001]]),
            ],
        }

        result = calculate_safe_route(map_data, [0.001, 0.001], [0.009, 0.001])

        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["road_segments"], 3)
        self.assertTrue(any(latitude > 0.001 for _, latitude in result["geometry"]["coordinates"]))

    def test_route_fails_when_all_connecting_roads_are_blocked(self):
        map_data = {
            "bbox": self.bbox,
            "features": [
                road([[0.001, 0.001], [0.009, 0.001]], blocked=True),
                road([[0.009, 0.001], [0.001, 0.001]], risk="blocked"),
            ],
        }

        result = calculate_safe_route(map_data, [0.001, 0.001], [0.009, 0.001])

        self.assertEqual(result["status"], "FAILED")
        self.assertTrue(result["blocked_edges_excluded"])

    def test_points_must_be_inside_assessment_bounds(self):
        with self.assertRaisesRegex(ValueError, "inside the assessment bounds"):
            calculate_safe_route(
                {"bbox": self.bbox, "features": []},
                [-0.001, 0.001],
                [0.009, 0.001],
            )


if __name__ == "__main__":
    unittest.main()
