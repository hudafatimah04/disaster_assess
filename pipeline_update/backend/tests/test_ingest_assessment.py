"""Tests for class-99 raster support and POST /api/v1/severity/ingest-assessment."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException
import geopandas as gpd
import networkx as nx
import numpy as np
from PIL import Image
from shapely.geometry import Point, box

from app.gis.raster_parser import parse_damage_geotiff, summarize_raster_mask_coverage
from app.routers import api


class _StubRouter:
    def __init__(self, bounds, cache_dir=None, cache_ttl_hours=24):
        self.graph = nx.MultiDiGraph(crs="EPSG:4326")
        self.graph.add_node(1, x=90.500, y=26.100)
        self.graph.add_node(2, x=90.505, y=26.100)
        self.graph.add_edge(1, 2, 0, length=550.0, travel_time=40.0, highway="primary")
        self.critical_infrastructure = gpd.GeoDataFrame(
            {"name": ["Goalpara Hospital"], "infra_type": ["hospital"]},
            geometry=[Point(90.502, 26.101)],
            crs="EPSG:4326",
        )


class TestIngestAssessmentAndClass99(unittest.TestCase):
    def setUp(self) -> None:
        self.previous_state = api._state_snapshot()

    def tearDown(self) -> None:
        api.init_state(
            self.previous_state["router"],
            self.previous_state["damage_gdf"],
            self.previous_state["map_center"],
            self.previous_state["buildings_gdf"],
            self.previous_state["critical_infrastructure_gdf"],
            severity_engine_inst=self.previous_state.get("severity_engine"),
            imagery_provenance=self.previous_state.get("imagery_provenance"),
            run_assessment=False,
        )

    def test_summarize_mask_and_parse_with_class_99(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tif_path = Path(tmp) / "masked_damage.tif"
            # Mix intact (1), damaged (2), destroyed (4), background (0), and Masked (99)
            arr = np.zeros((16, 16), dtype=np.uint8)
            arr[0:4, 0:4] = 4
            arr[4:8, 4:8] = 1
            arr[8:12, 8:12] = 99
            try:
                import rasterio
                from rasterio.transform import from_origin

                with rasterio.open(
                    tif_path,
                    "w",
                    driver="GTiff",
                    height=16,
                    width=16,
                    count=1,
                    dtype="uint8",
                    crs="EPSG:4326",
                    transform=from_origin(90.500, 26.102, 0.0001, 0.0001),
                    nodata=0,
                ) as dst:
                    dst.write(arr, 1)
            except ImportError:
                Image.fromarray(arr).save(tif_path)

            summary = summarize_raster_mask_coverage(str(tif_path))
            self.assertEqual(summary["total_pixels"], 256)
            self.assertEqual(summary["masked_pixels"], 16)
            self.assertAlmostEqual(summary["cloud_obscured_percent"], 6.25, places=2)

            gdf = parse_damage_geotiff(str(tif_path))
            self.assertFalse(gdf.empty)
            self.assertIn("destroyed", set(gdf["damage_class"]))
            self.assertIn("intact", set(gdf["damage_class"]))
            self.assertNotIn(99, set(gdf.get("raster_val", [])))

    def test_ingest_assessment_endpoint_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tif_path = tmp_dir / "damage_map.tif"
            arr = np.zeros((16, 16), dtype=np.uint8)
            arr[0:4, 0:4] = 2
            arr[8:12, 8:12] = 99
            Image.fromarray(arr).save(tif_path)

            meta_path = tmp_dir / "pipeline_result.json"
            meta_path.write_text(
                json.dumps(
                    {
                        "stages": {
                            "acquisition": {
                                "metadata": {
                                    "sensor_mode": "sar_pair",
                                    "degraded_from": "paired",
                                    "selection": {
                                        "s1_post": {
                                            "scene_id": "S1A_POST_NRT",
                                            "acquisition_datetime_utc": "2025-02-06T12:00:00Z",
                                        }
                                    },
                                    "freshness": {
                                        "s1_post": {
                                            "acquisition_datetime_utc": "2025-02-06T12:00:00Z",
                                            "image_age_hours": 1.25,
                                        }
                                    },
                                }
                            },
                            "inference": {
                                "metadata": {
                                    "sensor_mode": "sar_pair",
                                    "degraded_from": "paired",
                                    "model": "xbd-s12-s1",
                                    "cloud_obscured_percent": 6.25,
                                }
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )

            sample_gdf = gpd.GeoDataFrame(
                {"damage_class": ["damaged"], "raster_val": [2]},
                geometry=[box(90.500, 26.100, 90.502, 26.102)],
                crs="EPSG:4326",
            )

            with (
                patch.dict(
                    os.environ,
                    {
                        "DAMAGE_RASTER_DIR": str(tmp_dir),
                        "OVERTURE_BUILDINGS_PATH": str(tmp_dir / "no_overture_buildings.geojson"),
                        "POPULATION_CACHE_DIR": str(tmp_dir / "pop_cache"),
                    },
                ),
                patch.object(api, "parse_damage_geotiff", return_value=sample_gdf),
                patch.object(api, "DisasterRouter", side_effect=_StubRouter),
                patch.object(api, "apply_risk_aware_penalties", return_value=1),
            ):
                body = api.ingest_pipeline_assessment(
                    api.IngestAssessmentRequest(
                        tif_path=str(tif_path),
                        assessment_metadata_path=str(meta_path),
                    )
                )
                self.assertEqual(body["status"], "SUCCESS")
                self.assertEqual(body["provenance"]["sensor_mode"], "sar_pair")
                self.assertEqual(body["provenance"]["degraded_from"], "paired")
                self.assertEqual(body["provenance"]["image_age_hours"], 1.25)
                self.assertEqual(body["provenance"]["cloud_obscured_percent"], 6.25)
                self.assertIn("total_grid_cells_assessed", body["assessment_summary"])
                self.assertIn("priority_recommendation", body["assessment_summary"])

                stats = api.get_dashboard_stats()
                self.assertEqual(stats["imagery_provenance"]["sensor_mode"], "sar_pair")

                assessments = api.get_assessment_requests()
                self.assertEqual(assessments[0]["imagery_provenance"]["scene_id"], "S1A_POST_NRT")

                with self.assertRaises(HTTPException) as ctx:
                    api.ingest_pipeline_assessment(
                        api.IngestAssessmentRequest(tif_path=str(Path("C:/outside/evil.tif")))
                    )
                self.assertEqual(ctx.exception.status_code, 400)


if __name__ == "__main__":
    unittest.main()
