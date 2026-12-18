import unittest
from unittest.mock import patch

import pandas as pd
from fastapi import HTTPException

from app.routers import api


class DemoSummaryApiTests(unittest.TestCase):
    def setUp(self):
        self.damage = pd.DataFrame({"damage_class": ["intact", "damaged", "destroyed"]})
        self.buildings = pd.DataFrame(
            {"damage_class": ["intact", "damaged", "destroyed", "unclassified"]}
        )

    def test_assessment_uses_loaded_data_counts_and_is_labeled_as_demo(self):
        with patch.object(
            api,
            "_state_snapshot",
            return_value={"damage_gdf": self.damage, "buildings_gdf": self.buildings},
        ):
            result = api.get_assessment_requests()[0]

        self.assertEqual(result["status"], "Demo data loaded")
        self.assertTrue(result["is_demo"])
        self.assertEqual(result["total_polygons"], 3)
        self.assertEqual(result["total_buildings"], 4)
        self.assertEqual(result["buildings_affected"], 2)
        self.assertEqual(result["severe_damage_count"], 1)
        self.assertEqual(result["count_source"], "building_footprints")

    def test_priority_mission_is_marked_as_example_and_uses_loaded_counts(self):
        with patch.object(
            api,
            "_state_snapshot",
            return_value={"damage_gdf": self.damage, "buildings_gdf": self.buildings},
        ):
            result = api.get_priority_mission()

        self.assertTrue(result["is_demo"])
        self.assertIn("EXAMPLE ONLY", result["status"])
        self.assertEqual(result["building_damage"], "1 severe / 2 affected buildings in loaded assessment")
        self.assertEqual(result["distance_km"], "N/A")

    def test_no_loaded_map_has_no_assessment_or_priority_mission(self):
        with patch.object(api, "_state_snapshot", return_value={"damage_gdf": None}):
            self.assertEqual(api.get_assessment_requests(), [])
            with self.assertRaises(HTTPException) as error:
                api.get_priority_mission()

        self.assertEqual(error.exception.status_code, 503)

    def test_dashboard_marks_mission_count_as_estimated(self):
        with patch.object(
            api,
            "_state_snapshot",
            return_value={"damage_gdf": self.damage, "buildings_gdf": self.buildings},
        ):
            result = api.get_dashboard_stats()

        self.assertEqual(result["active_disasters"], 1)
        self.assertEqual(result["buildings_affected"], 2)
        self.assertEqual(result["severe_damage_count"], 1)
        self.assertTrue(result["rescue_missions_is_estimate"])

    def test_damage_regions_are_not_reported_as_building_footprints(self):
        with patch.object(api, "_state_snapshot", return_value={"damage_gdf": self.damage}):
            assessment = api.get_assessment_requests()[0]
            mission = api.get_priority_mission()

        self.assertEqual(assessment["total_buildings"], 0)
        self.assertEqual(assessment["count_source"], "damage_polygons")
        self.assertIn("building footprints unavailable", mission["building_damage"])


if __name__ == "__main__":
    unittest.main()
