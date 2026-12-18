import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import rasterio
    from rasterio.transform import from_origin
except ImportError:
    rasterio = None

from app.gis.raster_parser import classify_building_footprints, parse_damage_geotiff


class DamageRasterTests(unittest.TestCase):
    @unittest.skipIf(rasterio is None, "rasterio is not installed in this environment")
    def test_parser_preserves_all_supported_severity_values(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            raster_path = Path(temp_dir) / "classes.tif"
            with rasterio.open(
                raster_path,
                "w",
                driver="GTiff",
                width=5,
                height=1,
                count=1,
                dtype="uint8",
                crs="EPSG:32646",
                transform=from_origin(262140, 2897870, 4, 4),
            ) as raster:
                raster.write(np.array([[0, 1, 2, 3, 4]], dtype=np.uint8), 1)

            damage = parse_damage_geotiff(str(raster_path))

        self.assertEqual(
            set(damage["damage_class"]),
            {"intact", "damaged", "major-damage", "destroyed"},
        )

    def test_goalpara_damage_classes_and_building_overlay(self):
        data_dir = Path(__file__).resolve().parents[1] / "data"
        damage = parse_damage_geotiff(str(data_dir / "damage_map.tif"))

        self.assertEqual(set(damage["damage_class"]), {"intact", "damaged"})

        buildings = classify_building_footprints(
            str(data_dir / "overture_buildings.geojson"),
            damage,
        )
        self.assertEqual(len(buildings), 594)
        self.assertTrue(set(buildings["damage_class"]).issubset({"intact", "damaged", "unclassified"}))
        self.assertIn("damaged", set(buildings["damage_class"]))


if __name__ == "__main__":
    unittest.main()
