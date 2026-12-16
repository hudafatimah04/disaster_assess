# Disaster Assessment Studio

A local assessment interface for historical disasters, using the xBD-S12 satellite imagery pipeline, severity analysis, and GIS mapping. There are two interfaces: a browser website (MapLibre) and the original Flutter web interface. Both use the same Python assessment API and bundled dataset.

## 1. Get the project

Install Git and Python 3.12 or newer. Open PowerShell:

```powershell
git clone https://github.com/hudafatimah04/disaster_assess.git
cd disaster_assess
```

The required AI and severity source code is included in `pipeline_main/` so a separate download of the team's Main/backend repositories is unnecessary. The repository contains neither credentials nor Python/Flutter installations or downloaded model weights.

## 2. Fastest demo: view saved results

No Earth Engine account, model downloads, Flutter, or additional Python packages are needed for the website's saved-result mode.

```powershell
python website/server.py
```

Open **http://127.0.0.1:8092** in Chrome. Choose an incident, then choose **Open saved result**. Keep the PowerShell window running. Internet is needed for the MapLibre library and satellite basemap tiles.

The published archives contain seven completed runs, including repeats of Goalpara town, three separate Palisades wildfire selections, and Morigaon (the original Assam flood run was internally named Goalpara but its coordinates are near Morigaon). Each includes the original assessment boundary/dates, damage and severity GeoJSON and derived GeoTIFF. Available original source rasters for the Palisades and Morigaon runs are included for reruns. Facility properties have been limited to mapping-relevant tags. Wayanad, Valencia and Lahaina are available as new-run presets without saved results.

Map outlines distinguish the requested area from the area actually analyzed. Results are AI estimates, not surveyed damage. Population weighting is neutral where no population raster was provided. OSM data: © OpenStreetMap contributors (https://www.openstreetmap.org/copyright). Sentinel imagery: Copernicus Sentinel data; source dates are shown in the website.

## 3. Set up the real AI pipeline (once)

To run a fresh assessment, install the pipeline's dependencies and authenticate Earth Engine. These steps use Windows PowerShell from the repository root:

```powershell
python -m pip install uv
cd pipeline_main
python -m uv sync --locked --no-install-package gdal
.\.venv\Scripts\python.exe -c "import rasterio, geopandas, torch, ee, geemap, torchgeo, segmentation_models_pytorch, osmnx; print('Dependencies ready')"
cd ..
```

The explicit GDAL package is skipped on Windows because it requires a native build. Rasterio supplies the raster operations used by the assessment worker. If installing on another OS, create an appropriate Python environment and point `ASSESSMENT_PYTHON` at its interpreter.

When no local building-footprint GeoJSON is configured, assessments query OpenStreetMap for building footprints inside the prediction raster bounds. Results are cached with the OSM data; if the query is unavailable or returns no polygon buildings, the map retains the model's raster-derived regions and labels them as such.

Existing saved results are not rewritten automatically. The Flutter assessment screen flags results without footprint metadata; run a fresh assessment to apply footprint alignment. OSM coverage and service availability still determine whether footprint outlines can be supplied for a particular area.

Create an Earth Engine-enabled Google Cloud project using your own account. Register the project for Earth Engine and authenticate:

```powershell
.\pipeline_main\.venv\Scripts\earthengine.exe authenticate
$env:ASSESSMENT_EE_PROJECT = "YOUR_EARTH_ENGINE_PROJECT_ID"
$env:ASSESSMENT_PYTHON = (Resolve-Path .\pipeline_main\.venv\Scripts\python.exe).Path
```

Run the server from the same PowerShell window so it inherits these variables. Credentials remain in your local Earth Engine configuration, never in project files. Initial model weights may download from the Hugging Face Hub. The pipeline also needs access to satellite imagery services and OpenStreetMap road data. A fresh run can fail if required imagery is unavailable or clouds eliminate the valid overlap.

Optional variables:
- `ASSESSMENT_LOCAL_DATA`: local directory (or OS-separated directories) containing compatible satellite GeoTIFFs. The published imagery cache is searched automatically.
- `OVERTURE_BUILDINGS_PATH`: optional local building-footprint GeoJSON; otherwise footprints are queried from OpenStreetMap for the active raster bounds.
- `OSMNX_CACHE_DIR`: optional cache directory for OpenStreetMap roads, facilities and building footprints.
- `POPULATION_RASTER_PATH`: a compatible population-density raster.
- `ASSESSMENT_MAIN`: path to another compatible checkout of the Main pipeline if needed.

## 4. Run a new assessment in the website

```powershell
python website/server.py
```

Open http://127.0.0.1:8092, select an incident or region, choose pre/post date windows and click **Run assessment**. The interface shows acquisition, preprocessing, inference, roads/facilities, severity analysis and publishing progress. New results are written under `backend/assessment_runs/` and remain on your machine. The server looks up prior downloads first. The saved-result option opens existing matching results without inference.

## 5. Original Flutter web app

Install a Flutter SDK with Dart 3.13.7 or later and Chrome. Start the original API in terminal 1 (set the environment variables in that terminal if running new assessments):

```powershell
python backend/server.py
```

In terminal 2, at the repository root:

```powershell
flutter pub get
flutter run -d chrome --web-port 8091
```

Open http://localhost:8091. Select a preset and choose **Open saved result** or **Run assessment**. The default API address is http://127.0.0.1:8090. The website and Flutter can be used separately, but avoid starting simultaneous inference jobs.

After a result loads, choose **Plan safe route**, then tap a start point and destination on the map. The route uses the selected assessment's road layer, avoids blocked links, and prefers lower-risk roads. Older saved maps can be routed if they contain roads, but their damage outlines are not refreshed automatically.

The separate Main FastAPI router can be hosted for direct API use. To initialize it from a raster on startup, set `DAMAGE_RASTER_DIR` to its parent folder and `INITIAL_DAMAGE_RASTER` to its filename, then run:

```powershell
cd pipeline_main
$env:PYTHONPATH = (Resolve-Path .\backend).Path
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --port 8093
```

Without `INITIAL_DAMAGE_RASTER`, call `POST /api/v1/reload-damage-map` before using the routing endpoints.

## 6. Files and local data

- `backend/`: local API, worker, GeoTIFF conversion and bundled saved results.
- `lib/` and `web/`: Flutter interface.
- `website/`: standalone MapLibre interface and server.
- `pipeline_main/`: bundled AI and severity source and dependency metadata (upstream license retained).
- `RESPONSE_PLAN.md`: paused Victim and Rescuer requirements.

Do not commit API tokens, service account JSON, Earth Engine credentials, environment files, local databases, model weights, worker logs or new acquisition directories. The Git exclusions deliberately allow only the specific published archive rasters.
