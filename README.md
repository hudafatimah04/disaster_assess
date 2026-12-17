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

The incident menu includes Palisades wildfire, Valencia floods, Antakya (Türkiye), Playa Grande (Venezuela), and Goalpara. The two earthquake archives publish AI damage only. Their road-fetch failures prevented severity and routing. Goalpara opens the completed preset result. The separate road-failure run is archived below.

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

Run the server from the same PowerShell window so it inherits these variables. To persist just the project ID for this checkout, save it as a single line in the ignored file `.env.ee-project` in the repository root. `ASSESSMENT_EE_PROJECT` takes precedence. Credentials remain in your local Earth Engine configuration, never in project files. Initial model weights may download from the Hugging Face Hub. The pipeline also needs access to satellite imagery services and OpenStreetMap road data. A fresh run can fail if required imagery is unavailable or clouds eliminate the valid overlap.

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


## Assessment issues and reproduction data

See the [saved-run folder index](backend/saved_runs/README.md) for the five incident names and their corresponding archive folders.

The **Satellite** basemap is Esri World Imagery. The **10 m / 30 m scale bar** describes the map view. The model uses its own dated Sentinel-1 and Sentinel-2 GeoTIFFs. The Goalpara screenshots show imagery at one zoom and Esri's unavailable tiles at a closer zoom, while Palisades still renders at a close zoom. Esri documents that its source imagery varies by location and zoom. For the reported Kashmir cloudburst and Wayanad zoom symptoms, record the event, location, exact zoom and tile response before drawing a conclusion about coverage. Switch to OpenStreetMap or zoom out to inspect overlays when the satellite basemap is blank. See [Esri imagery metadata](https://www.esri.com/arcgis-blog/products/arcgis-living-atlas/mapping/world-imagery-metadata-update).

Wayanad also had a separate inference-input issue reported as invalid pixels. Check cloud/nodata masks and shared valid coverage across the four aligned scenes, then check whether the shared area can fit the model patch. Small structures are a hypothesis for missed building damage after inference, separate from tile availability and invalid pixels. ISRO has already assessed Wayanad with satellite imagery and monitored Assam flooding. A defensible contribution would be a reproducible evaluation of building damage in selected Indian settlements, with coverage, invalid-pixel and false-negative rates recorded separately. See the [ISRO 2024–25 annual report](https://www.isro.gov.in/media_isro/pdf/AnnualReport/Annual_Report_2024_25_Eng.pdf#page=51).

### Invalid pixels during inference

The model needs a shared **128 × 128 pixel** patch with usable data across the four aligned inputs: Sentinel-1 before and after and Sentinel-2 before and after. Invalid pixels are missing or masked readings. Clouds and cloud shadows can mask Sentinel-2 pixels, while missing coverage or alignment edges can leave gaps in either sensor. The reported counts alone do not identify the cause.

We reproduced this in **Grindavík, Iceland** (the run referred to as Ireland) and saw the same error in **Wayanad, Kerala**. In Grindavík, run `67d398391ece47dea0b4d8be781838fe` had a largest shared valid square of **122 × 122** pixels. The earlier run `c8ad4c96083540f98d2c065f37c0ae70` had only **40 × 40**. Automatic cropping could not reach the model minimum in either case, so inference stopped before producing damage predictions. Missing Esri basemap tiles and OSM road-fetch failures occur at different stages.

For each retry, record the selected area, date windows, scene IDs, invalid-pixel count per input, and largest shared valid patch. Try different imagery dates when masked pixels fall inside the target area. Adjust the area when gaps are near its edges and a usable patch still covers the location of interest.

| Case | Archive | Diagnostic observation |
|---|---|---|
| Palisades | [Saved run](backend/saved_runs/37740dc9329b4b96b04f18cbe373bd88) | Comparison baseline |
| Valencia | [Saved run](backend/saved_runs/c42631b15a25408ea2803608ca263df7) | Comparison baseline |
| Türkiye, central Antakya | [Saved run](backend/saved_runs/e5dc31b00ec640b1863f6ca3ee0b402c) | 639 mapped damage-layer features labeled intact, 9 damaged. Sentinel-1 Jan 28 / Feb 15 and Sentinel-2 Jan 25 / Feb 14, 2023. The stadium reference previously discussed shows Kahramanmaraş, so compare against the same Antakya footprint. |
| Venezuela, Playa Grande | [Saved run](backend/saved_runs/5cc05be46b2544398d46ab88d8e4ea9b) | 43 mapped damage-layer features labeled intact, 2 damaged. Sentinel-1 Jun 6 / Jul 7 and Sentinel-2 May 28 / Jul 22, 2026. The reference comparison shows visible damage worth checking against the mapped coverage. |
| Goalpara, Assam | [Road-failure run](backend/saved_runs/7940faeef4f84b5d8f57da4acaa4adb6) and [completed preset](backend/saved_runs/e95ad86e6bd34d44a9ba47a76a5dfa1e) | The partial run labeled 13 mapped damage-layer features intact. Its July 14 optical and July 28 radar snapshots may miss local peak flooding. Compare against same-date flood extent and the actual analysis footprint. |

The partial archives keep their original failure statuses and include the selected area and date windows, source GeoTIFFs, prediction raster and map. Counts describe model output. For the earthquake cases, overlay matched building footprints from a reference assessment on the prediction raster and count damaged buildings missed **inside** the assessed coverage. Check the OSM road-fetch failure separately. The website and Flutter offer both earthquake reference pairs under **Before**, **After**, and **Compare** when you select either earthquake on the website or open its saved result in Flutter. The Antakya comparison uses the lower panels of [Maxar imagery in Zanoletti et al., Figure 1](https://link.springer.com/article/10.1007/s11356-024-32592-8/figures/1), captured September 27, 2021 and February 15, 2023. These published panels illustrate damage at a neighborhood scale and are not georegistered model inputs. See [Planet's event imagery](https://source.coop/planet/venezuela-earthquake-2026-06-24) and [HOT's Catia La Mar building assessment](https://huggingface.co/datasets/hotosm/venezuela_eq_2026/tree/main/catia_la_mar).
