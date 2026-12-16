import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import geopandas as gpd
from app.gis.building_footprints import load_building_footprints, resolve_building_damage
from shapely.geometry import LineString, Point, box


class BuildingFootprintTests(unittest.TestCase):
    def setUp(self):
        self.bounds = (90.0, 26.0, 90.004, 26.004)
        self.damage = gpd.GeoDataFrame(
            {"damage_class": ["intact", "damaged"]},
            geometry=[
                box(90.0, 26.0, 90.002, 26.002),
                box(90.002, 26.0, 90.004, 26.002),
            ],
            crs="EPSG:4326",
        )
        self.osm_features = gpd.GeoDataFrame(
            {"osmid": [1, 2, 3, 4]},
            geometry=[
                box(90.0005, 26.0005, 90.0015, 26.0015),
                box(90.0015, 26.0005, 90.0035, 26.0015),
                LineString([(90.0, 26.0), (90.001, 26.001)]),
                box(90.01, 26.01, 90.011, 26.011),
            ],
            crs="EPSG:4326",
        )

    def test_osm_footprints_are_filtered_and_classified_by_greatest_overlap(self):
        with tempfile.TemporaryDirectory() as cache_dir, patch(
            "app.gis.building_footprints.ox.features_from_bbox",
            return_value=self.osm_features,
        ) as fetch:
            classified, source = resolve_building_damage(
                self.damage,
                bounds=self.bounds,
                cache_dir=cache_dir,
            )

        fetch.assert_called_once_with(self.bounds, tags={"building": True})
        self.assertEqual(source, "osm")
        self.assertEqual(list(classified["damage_class"]), ["intact", "damaged"])
        self.assertTrue(classified["footprint"].all())
        self.assertTrue(classified.geometry.is_valid.all())
        self.assertEqual(set(classified.geometry.geom_type), {"Polygon"})
        self.assertTrue(all(geometry.intersects(box(*self.bounds)) for geometry in classified.geometry))
        self.assertTrue(classified.geometry.iloc[0].equals_exact(self.osm_features.geometry.iloc[0], 1e-10))

    def test_cached_footprints_are_used_without_an_osm_request(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            with patch(
                "app.gis.building_footprints.ox.features_from_bbox",
                return_value=self.osm_features,
            ):
                first, source = load_building_footprints(
                    self.bounds,
                    cache_dir=cache_dir,
                )
            self.assertEqual(source, "osm")

            with patch("app.gis.building_footprints.ox.features_from_bbox") as fetch:
                cached, source = load_building_footprints(
                    self.bounds,
                    cache_dir=cache_dir,
                )

        fetch.assert_not_called()
        self.assertEqual(source, "cache")
        self.assertEqual(len(cached), len(first))
        self.assertTrue(cached.geometry.is_valid.all())

    def test_stale_cache_is_used_when_osm_is_unavailable(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            with patch(
                "app.gis.building_footprints.ox.features_from_bbox",
                return_value=self.osm_features,
            ):
                load_building_footprints(self.bounds, cache_dir=cache_dir)

            cache_file = next(Path(cache_dir).glob("buildings-*.geojson"))
            stale_time = time.time() - 3600
            import os

            os.utime(cache_file, (stale_time, stale_time))
            with patch(
                "app.gis.building_footprints.ox.features_from_bbox",
                side_effect=RuntimeError("Overpass unavailable"),
            ):
                cached, source = load_building_footprints(
                    self.bounds,
                    cache_dir=cache_dir,
                    cache_ttl_hours=0.001,
                )

        self.assertEqual(source, "stale-cache")
        self.assertEqual(len(cached), 2)

    def test_no_polygon_features_returns_raster_fallback_signal(self):
        non_polygons = gpd.GeoDataFrame(
            {"osmid": [1]},
            geometry=[Point(90.001, 26.001)],
            crs="EPSG:4326",
        )
        with tempfile.TemporaryDirectory() as cache_dir, patch(
            "app.gis.building_footprints.ox.features_from_bbox",
            return_value=non_polygons,
        ):
            buildings, source = resolve_building_damage(
                self.damage,
                bounds=self.bounds,
                cache_dir=cache_dir,
            )

        self.assertIsNone(buildings)
        self.assertEqual(source, "raster")


if __name__ == "__main__":
    unittest.main()
