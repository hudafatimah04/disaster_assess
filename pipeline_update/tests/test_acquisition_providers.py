import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import rasterio
from affine import Affine
from rasterio.transform import from_origin
from shapely.geometry import box

from src.acquisition.manager import AcquisitionManager
from src.acquisition.providers.sentinel1_gee import download_sentinel1
from src.acquisition.providers.sentinel2_stac import download_sentinel2, search_sentinel2_scenes
from src.application.disaster_request import DisasterRequest
from src.constants import S2_BANDS
from src.preprocessing.validation import validate_input_pair


class AcquisitionProviderTests(unittest.TestCase):
    def test_s1_download_uses_requested_aoi_and_date(self):
        request_aoi = box(10, 20, 11, 21)
        with tempfile.TemporaryDirectory() as tmpdir:

            def write_export(image, path, **kwargs):
                with rasterio.open(
                    path,
                    "w",
                    driver="GTiff",
                    width=2,
                    height=2,
                    count=2,
                    dtype="float32",
                    crs=kwargs["crs"],
                    transform=from_origin(10, 21, 10, 10),
                ) as dataset:
                    dataset.write(np.ones((2, 2, 2), dtype=np.float32))

            with (
                patch("src.acquisition.providers.sentinel1_gee._build_ee_collection") as build_collection,
                patch("src.acquisition.providers.sentinel1_gee.mosaic_by_date") as mock_mosaic,
                patch("src.acquisition.providers.sentinel1_gee.geemap.download_ee_image") as mock_download,
                patch("src.acquisition.providers.sentinel1_gee.shapely_to_gee", return_value="ee-geometry"),
            ):
                fake_collection = MagicMock()
                fake_collection.size.return_value.getInfo.return_value = 1
                fake_image = MagicMock()
                source_projection = MagicMock()
                fake_selected = MagicMock()
                fake_image.select.return_value = fake_selected
                fake_selected.select.return_value = fake_selected
                fake_selected.projection.return_value = source_projection
                source_projection.crs.return_value.getInfo.return_value = "EPSG:4326"
                fake_collection.first.return_value = fake_image
                fake_collection.aggregate_array.return_value.getInfo.return_value = ["S1A_test_scene"]
                build_collection.return_value = fake_collection
                mock_mosaic.return_value = fake_collection
                mock_download.side_effect = write_export

                out = download_sentinel1(
                    folder=tmpdir,
                    date="2024-07-01",
                    orbit_number=114,
                    geo=request_aoi,
                    bands=["VV", "VH"],
                    crs="EPSG:4326",
                    clip_to_geo=True,
                    force_recreate=False,
                    geo_crs="EPSG:4326",
                    direction="ASCENDING",
                )

                self.assertTrue(out.endswith("s1_2024-07-01_o114.tif"))
                build_collection.assert_called_once()
                args, kwargs = build_collection.call_args
                self.assertEqual(args[0].isoformat(), "2024-07-01")
                self.assertEqual(kwargs["geo"], request_aoi)
                self.assertEqual(kwargs["orbit_number"], 114)
                self.assertEqual(kwargs["direction"], "ASCENDING")
                fake_selected.setDefaultProjection.assert_called_once_with(source_projection)
                self.assertEqual(mock_download.call_args.kwargs["region"], "ee-geometry")
                self.assertEqual(mock_download.call_args.kwargs["scale"], 10)
                mock_download.assert_called_once()
                with rasterio.open(out) as dataset:
                    self.assertEqual(dataset.descriptions, ("VV", "VH"))
                    self.assertEqual(dataset.tags()["scene_ids"], '["S1A_test_scene"]')

    def test_s2_search_uses_valid_post_schema_and_transforms_projected_aoi(self):
        aoi = box(262220, 2897400, 262500, 2897680)
        with patch("src.acquisition.providers.sentinel2_stac.requests.post") as mock_post:
            mock_post.return_value.json.return_value = {
                "features": [
                    {
                        "type": "Feature",
                        "id": "S2A_20240701T000000",
                        "collection": "sentinel-2-l2a",
                        "bbox": [90.0, 26.0, 90.1, 26.1],
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [[[-180, -90], [180, -90], [180, 90], [-180, 90], [-180, -90]]],
                        },
                        "properties": {"datetime": "2024-07-01T00:00:00Z", "eo:cloud_cover": 5.0},
                        "assets": {
                            **{asset: {"href": f"https://example.invalid/{asset}.tif"} for asset in ["blue", "green", "red"]},
                            "scl": {"href": "https://example.invalid/scl.tif"},
                        },
                    }
                ]
            }

            scenes = search_sentinel2_scenes(
                start_date="2024-07-01",
                end_date="2024-07-02",
                aoi=aoi,
                aoi_crs="EPSG:32646",
                bands=["B2", "B3", "B4"],
                max_results=10,
            )

            self.assertEqual(len(scenes), 1)
            self.assertEqual(scenes[0]["id"], "S2A_20240701T000000")
            self.assertEqual(scenes[0]["bands"], ["B2", "B3", "B4"])
            self.assertTrue(scenes[0]["aoi_covered"])
            self.assertEqual(scenes[0]["scl_asset"]["href"], "https://example.invalid/scl.tif")
            self.assertEqual(mock_post.call_args.kwargs["json"]["collections"], ["sentinel-2-l2a"])
            self.assertEqual(mock_post.call_args.kwargs["json"]["sortby"], [{"field": "properties.datetime", "direction": "asc"}])
            self.assertIn("2024-07-01T00:00:00Z/2024-07-02T23:59:59Z", mock_post.call_args.kwargs["json"]["datetime"])
            intersects = mock_post.call_args.kwargs["json"]["intersects"]
            self.assertEqual(intersects["type"], "Polygon")
            self.assertTrue(-180 <= intersects["coordinates"][0][0][0] <= 180)
            self.assertTrue(-90 <= intersects["coordinates"][0][0][1] <= 90)

    def test_s2_search_rejects_features_without_requested_assets(self):
        with patch("src.acquisition.providers.sentinel2_stac.requests.post") as mock_post:
            mock_post.return_value.json.return_value = {
                "features": [
                    {
                        "type": "Feature",
                        "id": "scene-with-missing-band",
                        "collection": "sentinel-2-l2a",
                        "properties": {"datetime": "2024-07-01T00:00:00Z", "eo:cloud_cover": 5.0},
                        "assets": {"blue": {"href": "https://example.invalid/blue.tif"}},
                    }
                ]
            }
            scenes = search_sentinel2_scenes(start_date="2024-07-01", bands=["B2", "B3"])
            self.assertEqual(scenes, [])

    def test_s2_download_writes_all_requested_bands_and_provenance(self):
        bands = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]
        with tempfile.TemporaryDirectory() as tmpdir:
            asset_paths = {}
            for index, asset_name in enumerate(
                ["coastal", "blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir", "nir08", "nir09", "swir16", "swir22"],
                start=1,
            ):
                path = Path(tmpdir) / f"{asset_name}.tif"
                with rasterio.open(
                    path,
                    "w",
                    driver="GTiff",
                    width=5,
                    height=5,
                    count=1,
                    dtype="uint16",
                    crs="EPSG:32646",
                    transform=from_origin(262200, 2897700, 10, 10),
                ) as source:
                    source.write((np.arange(25, dtype=np.uint16).reshape(5, 5) + index * 10), 1)
                asset_paths[asset_name] = {"href": str(path)}

            scene = {
                "id": "S2A_46RBP_20240525_0_L2A",
                "acquisition_date": "2024-05-25",
                "bands": bands,
                "assets": {band: asset_paths[asset] for band, asset in zip(bands, asset_paths, strict=True)},
                "cloud_coverage": 0.73,
                "source": "earth-search",
            }
            output_dir = Path(tmpdir) / "output"
            with patch("src.acquisition.providers.sentinel2_stac.search_sentinel2_scenes", return_value=[scene]):
                output_path = download_sentinel2(
                    out_folder=output_dir,
                    date="2024-05-25",
                    aoi=box(262210, 2897660, 262240, 2897690),
                    aoi_crs="EPSG:32646",
                    bands=bands,
                )

            with rasterio.open(output_path) as output:
                values = output.read()
                self.assertEqual(output.count, 12)
                self.assertEqual(output.crs.to_string(), "EPSG:32646")
                self.assertEqual(output.res, (10.0, 10.0))
                self.assertEqual(list(output.descriptions), bands)
                self.assertEqual(output.tags()["scene_id"], scene["id"])
                self.assertGreater(float(values.std()), 0.0)

    def test_acquisition_manager_fetches_missing_roles_individually(self):
        request = DisasterRequest(
            location="Test disaster",
            pre_date_range=("2024-07-01", "2024-07-05"),
            post_date_range=("2024-07-10", "2024-07-15"),
            aoi=box(0, 0, 1, 1),
        )
        manager = AcquisitionManager(request=request, local_roots=[])
        decision = {
            "missing": ["s1_pre", "s2_post"],
            "reused": [],
            "unsuitable": [],
            "replacement_required": ["s1_pre", "s2_post"],
            "roles": {
                "s1_pre": {"status": "missing", "path": None, "candidate": None},
                "s1_post": {"status": "available", "path": "/tmp/s1_post.tif", "candidate": {}},
                "s2_pre": {"status": "available", "path": "/tmp/s2_pre.tif", "candidate": {}},
                "s2_post": {"status": "missing", "path": None, "candidate": None},
            },
        }

        s1_scene = {
            "id": "S1_TEST",
            "acquisition_date": "2024-07-03",
            "relative_orbit": 114,
            "orbit_direction": "ASCENDING",
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[-180, -90], [180, -90], [180, 90], [-180, 90], [-180, -90]]],
            },
        }
        s2_scene = {
            "id": "S2_TEST",
            "acquisition_date": "2024-07-12",
            "cloud_coverage": 5.0,
            "scl_asset": {"href": "https://example.invalid/scl.tif"},
        }
        with (
            patch("src.acquisition.manager.get_s1_collection", return_value=[s1_scene]),
            patch("src.acquisition.manager.search_sentinel2_scenes", return_value=[s2_scene]),
            patch(
                "src.acquisition.manager.inspect_s2_aoi_scl_coverage",
                return_value={"aoi_pixel_count": 100, "valid_pixel_count": 100, "aoi_valid_percent": 100.0, "class_counts": {"4": 100}},
            ),
            patch("src.acquisition.manager.download_sentinel1", return_value="/tmp/s1_pre.tif") as mock_s1,
            patch("src.acquisition.manager.download_sentinel2", return_value="/tmp/s2_post.tif") as mock_s2,
            patch.object(
                manager,
                "_inspect_acquired",
                side_effect=[
                    {"path": "/tmp/s1_pre.tif", "scene_ids": ["S1_TEST"], "acquisition_date": "2024-07-03", "bands": ["VV", "VH"], "suitable": True},
                    {
                        "path": "/tmp/s2_post.tif",
                        "scene_ids": ["S2_TEST"],
                        "acquisition_date": "2024-07-12",
                        "bands": S2_BANDS,
                        "suitable": True,
                        "scl_asset_href": "https://example.invalid/scl.tif",
                    },
                ],
            ),
        ):
            result = manager.fetch_remote_missing(decision)

        self.assertEqual(result["roles"]["s1_pre"]["status"], "downloaded")
        self.assertEqual(result["roles"]["s2_post"]["status"], "downloaded")
        mock_s1.assert_called_once()
        mock_s2.assert_called_once()
        self.assertEqual(mock_s1.call_args.kwargs["scene_id"], "S1_TEST")
        self.assertEqual(mock_s1.call_args.kwargs["date"], "2024-07-03")
        self.assertEqual(mock_s2.call_args.kwargs["scene_id"], "S2_TEST")
        self.assertEqual(mock_s2.call_args.kwargs["start_date"], "2024-07-10")
        self.assertEqual(mock_s2.call_args.kwargs["end_date"], "2024-07-15")
        self.assertIsNone(mock_s2.call_args.kwargs["max_cloud_cover"])
        s2_selection = result["roles"]["s2_post"]["selection"]
        self.assertFalse(s2_selection["cloud_cover_filter_applied"])
        self.assertEqual(s2_selection["candidate_scenes"][0]["scene_id"], "S2_TEST")
        self.assertEqual(s2_selection["candidate_scenes"][0]["aoi_clear_fraction"], 1.0)

    def test_failed_remote_downloads_are_signalled_as_errors(self):
        request = DisasterRequest(
            location="Test disaster",
            pre_date_range=("2024-07-01", "2024-07-05"),
            post_date_range=("2024-07-10", "2024-07-15"),
            aoi=box(0, 0, 1, 1),
        )
        manager = AcquisitionManager(request=request, local_roots=[])
        decision = {
            "roles": {
                "s1_pre": {"status": "missing", "path": None, "candidate": None},
                "s1_post": {"status": "available", "path": "/tmp/x.tif", "candidate": {}},
                "s2_pre": {"status": "available", "path": "/tmp/x2.tif", "candidate": {}},
                "s2_post": {"status": "available", "path": "/tmp/x3.tif", "candidate": {}},
            },
            "replacement_required": ["s1_pre"],
        }

        with patch("src.acquisition.manager.get_s1_collection", side_effect=RuntimeError("GEE authentication required")):
            with self.assertRaisesRegex(RuntimeError, "Remote acquisition failed for s1_pre: GEE authentication required"):
                manager.fetch_remote_missing(decision)

        self.assertTrue(manager.optical_retry_available)
        self.assertEqual(request.sensor_mode, "paired")

    def test_downloaded_rasters_pass_validation(self):
        transform = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 0.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = {}
            for role in ["s1_pre", "s1_post"]:
                path = Path(tmpdir) / f"{role}.tif"
                with rasterio.open(
                    path,
                    "w",
                    driver="GTiff",
                    height=8,
                    width=8,
                    count=2,
                    dtype="float32",
                    crs="EPSG:4326",
                    transform=transform,
                ) as dataset:
                    dataset.update_tags(**{"band_1": "VV", "band_2": "VH"})
                    data = np.full((2, 8, 8), 0.0, dtype=np.float32)
                    dataset.write(data)
                paths[role] = str(path)

            for role in ["s2_pre", "s2_post"]:
                path = Path(tmpdir) / f"{role}.tif"
                with rasterio.open(
                    path,
                    "w",
                    driver="GTiff",
                    height=8,
                    width=8,
                    count=12,
                    dtype="float32",
                    crs="EPSG:4326",
                    transform=transform,
                ) as dataset:
                    data = np.full((12, 8, 8), 1.0, dtype=np.float32)
                    dataset.write(data)
                    for idx, name in enumerate(S2_BANDS, start=1):
                        dataset.set_band_description(idx, name)
                paths[role] = str(path)

            # update descriptions for S1 to match expected band names
            for role in ["s1_pre", "s1_post"]:
                with rasterio.open(paths[role], "r+") as dataset:
                    dataset.set_band_description(1, "VV")
                    dataset.set_band_description(2, "VH")

            validated = validate_input_pair(paths)
            self.assertEqual(set(validated), {"s1_pre", "s1_post", "s2_pre", "s2_post"})
            self.assertTrue(all(item["count"] in (2, 12) for item in validated.values()))


if __name__ == "__main__":
    unittest.main()
