import unittest

from geojson_utils import replace_non_finite_numeric_properties


class GeoJsonSerializationTests(unittest.TestCase):
    def test_non_finite_numeric_properties_are_json_safe(self):
        collection = {
            "features": [
                {"properties": {"adjusted_weight": float("inf"), "risk_multiplier": 2.5}},
                {"properties": {"adjusted_weight": None}},
            ]
        }

        result = replace_non_finite_numeric_properties(
            collection,
            ("adjusted_weight", "risk_multiplier"),
        )

        self.assertIsNone(result["features"][0]["properties"]["adjusted_weight"])
        self.assertEqual(result["features"][0]["properties"]["risk_multiplier"], 2.5)
        self.assertIsNone(result["features"][1]["properties"]["adjusted_weight"])


if __name__ == "__main__":
    unittest.main()
