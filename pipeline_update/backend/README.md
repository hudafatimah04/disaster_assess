# Disaster Management Backend

FastAPI backend for disaster damage maps, spatial analytics, and risk-aware
emergency routing. It loads a damage raster at startup, fetches the road graph
and critical facilities for the raster area from OpenStreetMap, and serves map
data and analytics as GeoJSON.

## Requirements

- Windows with Anaconda/Miniconda.
- Internet access on first startup (and whenever the OpenStreetMap cache needs
  refreshing). OSMnx queries OpenStreetMap/Overpass.
- The backend data files:
  - `backend/data/damage_map.tif` (required).
  - `backend/data/overture_buildings.geojson` (optional; if missing, map
    features are derived from raster damage regions).

If you already created the local `backend\ml-env` Conda environment, activate
it from Anaconda Prompt. This environment is machine-specific, is excluded
from Git, and must be recreated on other machines:

```cmd
conda activate G:\Disaster-Management-System-\backend\ml-env
```

If that environment is not available, create an environment and install the
backend dependencies:

```cmd
conda create -n disaster-backend python=3.12 -y
conda activate disaster-backend
conda install -c conda-forge geopandas rasterio osmnx networkx shapely pyproj folium -y
python -m pip install fastapi "uvicorn[standard]"
```

## Run locally

In Anaconda Prompt, activate the environment and start the API from the
`backend` directory. Starting from this directory ensures Python can import
the `app` package and that data/cache paths resolve correctly.

```cmd
conda activate G:\Disaster-Management-System-\backend\ml-env
cd /d G:\Disaster-Management-System-\backend
python -m uvicorn main:app --reload
```

Startup parses `data\damage_map.tif`, optionally overlays building footprints
from `data\overture_buildings.geojson`, downloads/loads the OSM road graph and
critical infrastructure for the raster bounds, and applies road damage risk.
Watch the console for startup errors. When ready, the API is available at
`http://127.0.0.1:8000`.

Useful browser pages:

- Interactive API documentation: `http://127.0.0.1:8000/docs`
- Alternative API documentation: `http://127.0.0.1:8000/redoc`
- OpenAPI JSON: `http://127.0.0.1:8000/openapi.json`
- Interactive Folium map: `http://127.0.0.1:8000/api/v1/demo/map`
- Standalone OpenFreeMap demo: `http://127.0.0.1:8000/demo/openfreemap`

Stop the server with **Ctrl+C** in the terminal running Uvicorn.

## Connect a client

Use the API base URL `http://127.0.0.1:8000` and send/receive JSON unless an
endpoint is described as HTML or GeoJSON. For Flutter, use the machine's LAN
IP (for example `http://192.168.1.20:8000`) when testing on a physical phone;
`127.0.0.1` on the phone refers to the phone itself. Android Emulator commonly
uses `http://10.0.2.2:8000` to reach the development computer.

CORS is currently configured to allow all origins for development. Restrict
`allow_origins` in `main.py` to the deployed client origins before exposing
the service in production. The API currently has no authentication; do not
expose it publicly without adding appropriate access controls.

The API uses latitude/longitude coordinates in `[latitude, longitude]` order
for request bodies. GeoJSON response geometries follow the GeoJSON convention
of `[longitude, latitude]`.

## API endpoints

All routes below are available after the startup data has initialized.

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/api/v1/severity/assess` | Executes the complete severity assessment pipeline on 2D pixel classification arrays, GeoTIFFs, or loaded raster state. |
| `GET` | `/api/v1/severity/zones` | Returns rule-based severity zones (CRITICAL, HIGH, MEDIUM, LOW, MINIMAL) as GeoJSON with all novel extracted variables. |
| `GET` | `/api/v1/analytics/variables` | Returns an analytical breakdown of the 5 Novel Extracted Variables (debris buffers, isolation, socio-spatial urgency, criticality, intact ratio). |
| `POST` | `/api/v1/population/query` | Dynamically pulls or estimates localized population density (people/km2) for any bounding box. |
| `GET` | `/api/v1/dashboard/stats` | Counts affected/severely damaged buildings, blocked roads, and estimated rescue missions. |
| `GET` | `/api/v1/assessments` | Lists the currently loaded assessment summary and polygon count. |
| `GET` | `/api/v1/missions/priority` | Returns the current priority mission summary. |
| `POST` | `/api/v1/routing/calculate` | Calculates a safe road route between two coordinates. |
| `POST` | `/api/v1/routing/nearest-hospital` | Finds the nearest reachable OSM hospital, clinic, or shelter. |
| `POST` | `/api/v1/missions/sos-dispatch` | Routes a responder base to a victim location, or reports isolation. |
| `POST` | `/api/v1/reload-damage-map` | Loads a new GeoTIFF and atomically updates damage, building, and road-risk state without restarting Uvicorn. |
| `GET` | `/api/v1/map/geojson` | Returns damage/building and road features as a GeoJSON FeatureCollection. |
| `GET` | `/api/v1/analytics/enriched-map` | Returns damage, roads, debris, infrastructure, isolation, and grid analytics as GeoJSON. |
| `GET` | `/api/v1/demo/map` | Serves an interactive Folium building-damage map as HTML. |
| `GET` | `/demo/openfreemap` | Serves the standalone OpenFreeMap demo HTML. |

### Dashboard and summary

**`GET /api/v1/dashboard/stats`**

Returns `active_disasters`, `buildings_affected`, `severe_damage_count`,
`blocked_road_segments`, and `rescue_missions`. Counts are computed from the
currently loaded raster/building data and road graph.

**`GET /api/v1/assessments`**

Returns the currently loaded Goalpara demo assessment with counts from the
loaded damage/building layers. The response is labeled as demo data; it is not
a persisted history of independent assessment jobs. An empty array means no
damage map is currently loaded.

**`GET /api/v1/missions/priority`**

Returns a clearly labeled example mission for the Goalpara demo. Building
damage counts come from the loaded assessment, but mission priority, location,
route status, distance, and travel time are illustrative placeholders. It is
not a dispatched mission; use the routing and SOS-dispatch endpoints for
calculated routes.

The dashboard's `rescue_missions` value is also an estimate based on severe
damage counts, not a count of created or dispatched missions. The response
includes `rescue_missions_is_estimate: true` to make this distinction explicit.

### Map and analytics

**`GET /api/v1/map/geojson`**

Returns a GeoJSON `FeatureCollection` containing building footprints when
available (otherwise raster damage regions) and road geometries with blockage
and risk properties.

**`GET /api/v1/analytics/enriched-map`**

Returns a GeoJSON `FeatureCollection` with building/damage-region, road,
debris-buffer, and analytics-grid features. Properties include damage
severity, debris blockage estimates, infrastructure criticality, network
isolation, intact/destroyed ratios, heavy-excavation recommendations, and
data-availability notes.

Optional query parameters:

| Parameter | Default | Limits / meaning |
| --- | ---: | --- |
| `debris_base_radius_m` | `30` | Greater than 0 and at most 100 metres. |
| `debris_probability_threshold` | `0.25` | 0–1; debris distance-decay threshold for flagging roads. |
| `grid_cell_size_m` | `100` | Greater than 0 and at most 10,000 metres. |
| `heavy_excavation_destroyed_ratio` | `0.25` | 0–1; destroyed share for machinery recommendation. |
| `minimum_destroyed_buildings` | `3` | Minimum 1 destroyed building for the recommendation. |

Example:

```text
GET http://127.0.0.1:8000/api/v1/analytics/enriched-map?grid_cell_size_m=150&debris_probability_threshold=0.3
```

All analysis buffers/grid calculations use a metric CRS and GeoJSON geometries
are exported in WGS 84. Debris blockage probabilities are distance-decay
estimates, not calibrated physical probabilities. The bundled raster may label
pixels only as intact or generically damaged; destroyed-specific metrics and
debris buffers require input with an explicit `destroyed` class. See
`data_availability` in feature properties.

### Severity Assessment Engine & Novel Extracted Variables

The backend includes a dedicated **Severity Assessment Engine** (`app/engine/severity_engine.py`) that processes AI model outputs, overlays OpenStreetMap networks and critical assets, dynamically pulls localized population density, and computes 5 novel extracted variables across localized metric grid cells:

#### 1. Output Processing Pipeline
- **2D Pixel Array to Polygons**: `convert_pixel_array_to_polygons()` vectorizes model 2D pixel classification arrays (`np.ndarray`) into georeferenced polygons with metric areas, perimeters, centroids, and damage severity scores (with or without GDAL/rasterio).
- **OSM Road & Infrastructure Overlay**: Spatial intersection overlays damage polygons onto OSM road networks and critical infrastructure layers (hospitals, clinics, power grids/substations, water systems, fire/police stations).
- **Dynamic Road Traversal Weight Updates**: `update_road_weights_dynamically()` recalculates edge traversal weights in `router.graph` based on proximity to destroyed building polygons and debris scatter buffers (applying continuous impedance penalties or hard blockages).
- **Rule-Based Severity Zones**: Localized grid cells ($100\text{m} \times 100\text{m}$) are classified into rule-based severity zones (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`, `MINIMAL`).

#### 2. Novel Extracted Variables
- **a. Debris Scatter Buffer**: Calculates expanding spatial radius $R = \min(R_{\max}, \max(R_{\text{base}}, R_{\text{base}} \sqrt{\text{Area} / A_{\text{ref}}}))$ from collapsed structures to probabilistically infer adjacent road blockages via exponential distance decay $P(\text{blockage}) = \exp(-d / R)$ without requiring explicit road labels.
- **b. Network Isolation Index**: Graph traversal algorithm (multi-source Dijkstra along unblocked roads) from emergency responder bases. Reachable zones receive normalized index $d / (d + d_{\text{ref}})$; disconnected / cut-off neighborhoods receive maximum isolation index $1.0$.
- **c. Socio-Spatial Urgency Multiplier**: Composite scoring variable multiplying AI structural damage classification by underlying localized population density:
  $$\text{Urgency Multiplier} = S_{\text{damage\_class}} \times \left(1.0 + \log_{10}\left(\max\left(1.0, \frac{\text{PopDensity}}{1000.0}\right)\right)\right)$$
  Prioritizes heavily populated hazard zones over uninhabited areas with identical physical damage.
- **d. Infrastructure Criticality Weight**: Scaled variable (hospitals: 5.0, power grids: 4.5, emergency stations: 4.5, water systems: 4.0) that **automatically escalates** the severity classification of a grid cell to `CRITICAL` whenever damage polygons intersect known hospitals or power grids.
- **e. Intact-to-Destroyed Ratio**: Localized density variable $R = N_{\text{intact}} / N_{\text{destroyed}}$ dictating whether heavy excavation machinery is required ($N_{\text{destroyed}} \ge 2$ and $P_{\text{destroyed}} \ge 0.25$ or $R \le 1.5$) vs delicate manual acoustic search when fragile intact buildings are adjacent.

#### 3. Dynamic Data Providers
- **Dynamic Population Provider** (`app/gis/population.py`): Dynamically pulls or estimates localized population density (people/km2) for any bounding box using public demographic data, local rasters, or spatial building footprint density with persistent disk caching.

### Routing and emergency dispatch

Routes follow OSM road geometries and avoid edges marked blocked or assigned
infinite routing weight. Route response `geometry` is a GeoJSON `LineString`.
Routing inputs use `[latitude, longitude]`; returned GeoJSON coordinates use
`[longitude, latitude]`.

**`POST /api/v1/routing/calculate`**

Request:

```json
{
  "origin": [26.1765, 90.6213],
  "destination": [26.1770, 90.6220]
}
```

Success response includes `status: "SUCCESS"`, `distance_m`, `route_cost`,
`nodes_count`, and the route `geometry`. A route failure is returned as HTTP
400 with a detail message.

**`POST /api/v1/routing/nearest-hospital`**

Request:

```json
{
  "current_location": [26.1765, 90.6213]
}
```

Returns the nearest reachable hospital, clinic, or shelter, its safe route,
and up to three reachable alternatives. Status is `SUCCESS` if a destination
is reachable, or `CRITICAL_ISOLATION` if none can be reached. HTTP 503 means
the router is not initialized or no facility destinations are available in
the downloaded OSM data.

**`POST /api/v1/missions/sos-dispatch`**

Request:

```json
{
  "responder_base": [26.1765, 90.6213],
  "victim_location": [26.1770, 90.6220]
}
```

Returns `status: "ROUTE_READY"` and a route when safe access exists; otherwise
returns `status: "CRITICAL_ISOLATION"` with `geometry: null` and an explanation.
Coordinates must be finite values within valid latitude/longitude ranges.

### Try the POST endpoints from Anaconda Prompt

Keep the API running in one terminal. In a second Anaconda Prompt, use
`curl.exe` (the JSON body is escaped for Windows Command Prompt):

```cmd
curl.exe -X POST "http://127.0.0.1:8000/api/v1/routing/calculate" -H "Content-Type: application/json" -d "{\"origin\":[26.1765,90.6213],\"destination\":[26.1770,90.6220]}"
curl.exe -X POST "http://127.0.0.1:8000/api/v1/routing/nearest-hospital" -H "Content-Type: application/json" -d "{\"current_location\":[26.1765,90.6213]}"
curl.exe -X POST "http://127.0.0.1:8000/api/v1/missions/sos-dispatch" -H "Content-Type: application/json" -d "{\"responder_base\":[26.1765,90.6213],\"victim_location\":[26.1770,90.6220]}"
```

The example coordinates are for demonstrating request shape. Choose points
within the loaded road graph's coverage for useful routes. For GET requests,
open the URL in a browser or run:

```cmd
curl.exe "http://127.0.0.1:8000/api/v1/map/geojson"
```

## OpenStreetMap downloads and cache

At startup the router uses `damage_map.tif` bounds in
`(min_lon, min_lat, max_lon, max_lat)` order to fetch a driving graph and
critical infrastructure from OpenStreetMap. The first download requires
internet access to Overpass; requests can be rate limited.

GraphML road graphs and infrastructure GeoJSON are cached under
`backend/cache/osmnx` by default. Entries are keyed by bounds/query, written
atomically, and refreshed after 24 hours. If refresh fails, a valid stale
cache is used. If infrastructure download fails with no cache, startup
continues without facility data; nearest-hospital requests will return HTTP
503 until facility data is available. Road graph download failure without a
valid cache prevents router startup.

Optional Anaconda Prompt settings (set before starting the server):

```cmd
set OSMNX_CACHE_DIR=G:\disaster-management-osm-cache
set OSMNX_CACHE_TTL_HOURS=24
set DAMAGE_RASTER_DIR=G:\Disaster-Management-System-\backend\data
```

`OSMNX_CACHE_TTL_HOURS` must be positive. To refresh a particular area
immediately, stop the server and remove only its matching graph/features
cache files before restarting.

## Reload damage data without restarting

The ML pipeline can write a new GeoTIFF and call
`POST /api/v1/reload-damage-map`. The endpoint parses the raster, recalculates
building classifications, loads or reuses the OSM graph for its new bounds,
reapplies damage-based road blockages, and then swaps the active map state.
Other API requests continue using the previous complete state until the new
one is ready. If validation or processing fails, the previous state remains
active and the endpoint returns an error.

For safety, raster paths must resolve inside `DAMAGE_RASTER_DIR`. The default
is `backend/data`; set that environment variable to the directory where the ML
pipeline writes its GeoTIFFs, before starting Uvicorn. Relative paths in the
request are resolved from that directory. Only `.tif` and `.tiff` files are
accepted. The file must be fully written and closed before the pipeline calls
the endpoint.

Request example:

```json
{
  "tif_path": "pipeline-output/latest_damage.tif"
}
```

In Anaconda Prompt:

```cmd
set DAMAGE_RASTER_DIR=G:\Disaster-Management-System-\backend\data
```

Then restart the backend once to load the environment setting. Each time the
pipeline produces a finished TIFF, call the reload endpoint without restarting
Uvicorn:

```cmd
curl.exe -X POST "http://127.0.0.1:8000/api/v1/reload-damage-map" -H "Content-Type: application/json" -d "{\"tif_path\":\"latest_damage.tif\"}"
```

On success, the response contains `status`, `processed_features`,
`blocked_road_segments`, raster `bounds`, and the new `map_center`. A missing
file returns HTTP 404; an invalid path returns HTTP 400; raster or spatial
processing errors return HTTP 422; inability to load a road network returns
HTTP 503. Check the backend log for detailed failure diagnostics.

## Standalone map preview

Open `enriched_map_demo.html` in a browser to inspect sample enriched GeoJSON
without running Flutter. The sample is clearly labeled, includes layer
controls, feature popups, and summary counts. Its basemap and MapLibre assets
load from public CDNs, so internet access is required. The **Try live API**
button uses `http://127.0.0.1:8000/api/v1/analytics/enriched-map`.

## Tests

From `backend` with the backend Conda environment active:

```cmd
python -m unittest discover -s tests -p "test_osm_router_cache.py" -v
python -m unittest discover -s tests -p "test_map_routing.py" -v
python -m unittest discover -s tests -p "test_spatial_analytics.py" -v
python -m unittest discover -s tests -p "test_raster_parser.py" -v
python -m unittest discover -s tests -p "test_emergency_routing.py" -v
python -m unittest discover -s tests -p "test_damage_map_reload.py" -v
```
