import numpy as np
import rasterio
from rasterio.transform import from_origin

def generate_mock_geotiff(output_path="mock_xbd_prediction.tif"):
    # Mock a 256x256 pixel patch centered near test coordinates
    width, height = 256, 256
    pixel_size = 0.0001  # degrees (~11 meters)
    west, north = 77.50, 12.95

    transform = from_origin(west, north, pixel_size, pixel_size)
    crs = "EPSG:4326"

    # Synthetic labels: 0=background, 1=intact, 2=minor, 3=major, 4=destroyed
    data = np.zeros((height, width), dtype=np.uint8)
    data[40:70, 40:70] = 1
    data[100:130, 80:110] = 3
    data[160:200, 150:190] = 4

    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype=np.uint8,
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(data, 1)

    print(f"Mock GeoTIFF written to {output_path}")

if __name__ == "__main__":
    generate_mock_geotiff()