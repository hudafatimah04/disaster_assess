import os
import geopandas as gpd
from shapely.geometry import Point, Polygon
import random

print("Recreating the edge-blast mock disaster data...")

# 1. The center of your map view
map_center_x = 77.498
map_center_y = 12.928

# 2. Shift the disaster epicenter to the EDGE (Top-Right)
epicenter = Point(77.502, 12.931)

polygons = []
damage_classes = []

# 3. Scatter buildings across the whole map area
for _ in range(200):
    dx = random.uniform(-0.0040, 0.0040)
    dy = random.uniform(-0.0040, 0.0040)
    
    bldg_x = map_center_x + dx
    bldg_y = map_center_y + dy
    
    w = 0.00007 
    poly = Polygon([
        (bldg_x - w, bldg_y - w),
        (bldg_x + w, bldg_y - w),
        (bldg_x + w, bldg_y + w),
        (bldg_x - w, bldg_y + w)
    ])
    polygons.append(poly)
    
    # Calculate distance to the shifted EDGE epicenter
    dist = Point(bldg_x, bldg_y).distance(epicenter)
    
    if dist < 0.00200:
        damage_classes.append('destroyed')       # Red (Only on the edge)
    elif dist < 0.00350:
        damage_classes.append('major-damage')    # Orange (Near the edge)
    else:
        damage_classes.append('intact')          # Green (Most of the map)

mock_buildings = gpd.GeoDataFrame(
    {'damage_class': damage_classes}, 
    geometry=polygons, 
    crs=4326
)

base_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(base_dir, 'data')
os.makedirs(data_dir, exist_ok=True)
output_path = os.path.join(data_dir, 'mock_damage_output.geojson')

mock_buildings.to_file(output_path, driver="GeoJSON")
print(f"SUCCESS: Edge-blast mock data saved to {output_path}")