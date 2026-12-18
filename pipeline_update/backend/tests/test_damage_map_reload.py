import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import geopandas as gpd
from fastapi import HTTPException
from shapely.geometry import box

from app.routers import api


class DamageMapReloadTests(unittest.TestCase):
    def setUp(self):
        self.previous_state = api._state_snapshot()
        self.damage = gpd.GeoDataFrame(
            {"damage_class": ["damaged"]},
            geometry=[box(90.0, 26.0, 90.01, 26.01)],
            crs="EPSG:4326",
        )

    def tearDown(self):
        api.init_state(
            self.previous_state["router"],
            self.previous_state["damage_gdf"],
            self.previous_state["map_center"],
            self.previous_state["buildings_gdf"],
            self.previous_state["critical_infrastructure_gdf"],
        )

    def test_reload_replaces_state_only_after_processing_succeeds(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            raster_path = Path(temp_dir, "next_damage.tif")
            raster_path.touch()
            new_router = type(
                "Router",
                (),
                {"critical_infrastructure": "new-facilities", "graph_source": "cache"},
            )()
            with (
                patch.dict(os.environ, {"DAMAGE_RASTER_DIR": temp_dir}),
                patch.object(api, "parse_damage_geotiff", return_value=self.damage) as parse,
                patch.object(api, "classify_building_footprints", return_value="new-buildings") as classify,
                patch.object(api, "DisasterRouter", return_value=new_router) as create_router,
                patch.object(api, "apply_risk_aware_penalties", return_value=7) as apply_penalties,
            ):
                response = api.reload_damage_map(
                    api.ReloadDamageMapRequest(tif_path="next_damage.tif")
                )

        self.assertEqual(response["status"], "SUCCESS")
        self.assertEqual(response["processed_features"], 1)
        self.assertEqual(response["blocked_road_segments"], 7)
        self.assertEqual(response["bounds"], [90.0, 26.0, 90.01, 26.01])
        self.assertAlmostEqual(response["map_center"][0], 26.005)
        self.assertAlmostEqual(response["map_center"][1], 90.005)
        parse.assert_called_once_with(str(raster_path.resolve()))
        classify.assert_called_once()
        create_router.assert_called_once()
        apply_penalties.assert_called_once_with(new_router, self.damage)
        state = api._state_snapshot()
        self.assertIs(state["router"], new_router)
        self.assertIs(state["damage_gdf"], self.damage)
        self.assertEqual(state["buildings_gdf"], "new-buildings")
        self.assertEqual(state["critical_infrastructure_gdf"], "new-facilities")

    def test_reload_rejects_missing_and_out_of_scope_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.dict(os.environ, {"DAMAGE_RASTER_DIR": temp_dir}):
                with self.assertRaises(HTTPException) as missing:
                    api.reload_damage_map(
                        api.ReloadDamageMapRequest(tif_path="missing.tif")
                    )
                self.assertEqual(missing.exception.status_code, 404)

                with self.assertRaises(HTTPException) as outside:
                    api.reload_damage_map(
                        api.ReloadDamageMapRequest(tif_path="../outside.tif")
                    )
                self.assertEqual(outside.exception.status_code, 400)

    def test_parse_failure_keeps_current_state(self):
        old_damage = self.previous_state["damage_gdf"]
        with tempfile.TemporaryDirectory() as temp_dir:
            Path(temp_dir, "invalid.tif").touch()
            with (
                patch.dict(os.environ, {"DAMAGE_RASTER_DIR": temp_dir}),
                patch.object(api, "parse_damage_geotiff", side_effect=ValueError("invalid raster")),
            ):
                with self.assertRaises(HTTPException) as raised:
                    api.reload_damage_map(
                        api.ReloadDamageMapRequest(tif_path="invalid.tif")
                    )

        self.assertEqual(raised.exception.status_code, 422)
        self.assertIs(api._state_snapshot()["damage_gdf"], old_damage)


if __name__ == "__main__":
    unittest.main()
