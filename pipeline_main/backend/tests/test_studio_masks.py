"""Check the integrated parser with masked and unclassified model pixels."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from app.gis.raster_parser import classify_building_footprints, parse_damage_geotiff


class TestStudioMasks(unittest.TestCase):
    def test_unknown_and_imputed_pixels_have_no_class(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "prediction.tif"
            with rasterio.open(path, "w", driver="GTiff", count=1, width=4, height=1,
                               dtype="uint8", crs=4326, transform=from_origin(3, 1, .001, .001)) as dst:
                dst.write(np.array([[1, 99, 2, 2]], dtype="uint8"), 1)
                dst.write_mask(np.array([[255, 255, 255, 0]], dtype="uint8"))
            polygons = parse_damage_geotiff(str(path))
            buildings = gpd.GeoDataFrame(geometry=[
                box(3.0002 + i * .001, .9992, 3.0008 + i * .001, .9998) for i in range(4)
            ], crs=4326)
            aligned = classify_building_footprints(buildings, polygons, bounds=(3, .999, 3.004, 1))
            self.assertEqual(list(aligned.damage_class), ["intact", "unclassified", "damaged", "unclassified"])
