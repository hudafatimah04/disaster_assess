# Disaster Assessment Studio

Built with [pretrained xBD-S12 models](https://huggingface.co/collections/prs-eth/xbd-s12) from [Olivier Dietrich et al.](https://arxiv.org/abs/2511.05461).

Compare satellite observations before and after an event, inspect predicted damage on building footprints, and explore how estimated debris and road access affect local severity. The MapLibre website and Flutter web app use the same Python assessment code.

**Research and demonstration use.** A red building is a model prediction or a labelled scenario assumption. Road restrictions are estimates. Verify damage and road conditions independently before making response decisions.

[Quick demo](#quick-demo) · [Full setup](#full-setup) · [Run the apps](#run-the-apps) · [Assessment modes](#assessment-modes) · [AI and GIS](#ai-and-gis) · [Troubleshooting](#troubleshooting)

## Quick demo

Use Git and Python 3.12. The following commands use Windows PowerShell.

```powershell
git clone https://github.com/hudafatimah04/disaster_assess.git
Set-Location disaster_assess
python website/server.py
```

1. Keep the terminal open. Visit [Disaster Assessment Studio](http://127.0.0.1:8092) in Chrome.
2. Select **Palisades wildfire**, **Valencia floods** or **Kashmir cloudbursts**. Keep the preset bounds and dates, then choose **Open saved result**.
3. To compare a simulated live event, select Palisades or Valencia, choose **Reset preset**, leave the disaster time blank and click **Open saved live result**.
4. Inspect building labels, switch result layers, compare images or open [Research & Technical Contributions](http://127.0.0.1:8092/research.html).

The saved website demo needs no AI packages, API credentials, Flutter installation or model weights. The map library and basemap tiles require internet access. Both live examples use real satellite observations around simulated event times. Reopening them does not start a download or inference job.

| Preset | Historical result | Saved live example |
| --- | --- | --- |
| Palisades, California | Wildfire assessment | Optical-only preview. 74 intact, 445 unclassified, 0 predicted damaged |
| Paiporta, Valencia | Flood assessment | Paired run. 1,855 intact, 1,045 unclassified, 61 predicted damaged |
| Chashoti, Kishtwar | Cloudburst assessment with 66 building outlines and ISRO comparison panels | No bundled live example |

The historical and live examples use different dates. Neither live example has independently verified damage labels. See the [archive index](backend/saved_runs/README.md) for the files and older incidents.

## Full setup

Complete these steps for new downloads or inference. Start in the cloned repository root. No sibling project checkout is required.

### 1. Install the worker environment

```powershell
python -m pip install uv
Set-Location pipeline_main
python -m uv sync --python 3.12 --locked --no-install-package gdal
.\.venv\Scripts\python.exe -c "import rasterio, geopandas, torch, ee, geemap, torchgeo, segmentation_models_pytorch, osmnx, boto3; print('Worker imports OK')"
Set-Location ..
$env:ASSESSMENT_PYTHON = (Resolve-Path .\pipeline_main\.venv\Scripts\python.exe).Path
```

The Windows setup skips the standalone GDAL source build. Rasterio supplies the raster operations used here. The worker loads acquisition, preprocessing and inference from `pipeline_update/` and the integrated GIS and routing modules from `pipeline_main/backend/`. Use the **pipeline_main** lockfile for the combined dependencies. On other systems set `ASSESSMENT_PYTHON` to the absolute path of the equivalent Python interpreter.

The first inference may download [xBD-S12 checkpoints](https://huggingface.co/collections/prs-eth/xbd-s12) from Hugging Face. Allow time and disk space for the dependencies, models and imagery.

### 2. Configure imagery access

| Source | Role | Setup |
| --- | --- | --- |
| Local files | Reuse compatible, dated GeoTIFFs before remote acquisition | Optional `ASSESSMENT_LOCAL_DATA` directories, separated by semicolons on Windows |
| Google Earth Engine | Calibrated Sentinel-1 radar for paired inference | Authenticate and supply an Earth Engine-enabled project |
| Element 84 Earth Search | Public Sentinel-2 optical search and downloads | No key |
| Copernicus Data Space (CDSE) | Public catalogue discovery and authenticated optical downloads | S3 keys for protected assets |

For Earth Engine, register your Google Cloud project for Earth Engine and run the following once per account.

```powershell
.\pipeline_main\.venv\Scripts\earthengine.exe authenticate
```

Save the project ID alone in **`.env.ee-project`** at the repository root, or set `$env:ASSESSMENT_EE_PROJECT` in the server terminal. The environment variable takes precedence.

For authenticated CDSE downloads, create **`.env.cdse`** beside this README. Use your own S3 credentials and replace both placeholders.

```dotenv
CDSE_S3_ACCESS_KEY=YOUR_ACCESS_KEY
CDSE_S3_SECRET_KEY=YOUR_SECRET_KEY
```

The backend also accepts those two environment variables. Leave both files out of Git. Never put credentials in Flutter, browser JavaScript, screenshots or logs. Public Earth Search and anonymous catalogue searches remain available without CDSE keys. Direct CDSE Sentinel-1 GRD is for discovery and monitoring only until calibration compatibility is validated.

Optional settings include `ASSESSMENT_S2_PROVIDER` (`earth-search`, `cdse` or `auto`), `OVERTURE_BUILDINGS_PATH` for local footprint GeoJSON, and `OSMNX_CACHE_DIR` for reusable road and facility data. Set variables before launching each server.

## Run the apps

Run each required process in a separate terminal at the repository root. Stop a server with **Ctrl+C**.

| Process | Command | Address |
| --- | --- | --- |
| Shared Python API for Flutter | `python backend/server.py` | http://127.0.0.1:8090 |
| MapLibre website | `python website/server.py` | http://127.0.0.1:8092 |
| Flutter web | Commands below | http://localhost:8091 |

The website works standalone. When both servers are running, it can use the shared API for assessments and its own server for saved live lookups. Avoid simultaneous inference jobs. The servers are intended for local use.

Install [Flutter](https://docs.flutter.dev/get-started/install) with a Dart version satisfying [pubspec.yaml](pubspec.yaml), then run the following with the API already running.

```powershell
flutter doctor
flutter pub get
flutter run -d chrome --web-port 8091
```

If the API uses another port, append `--dart-define=API_BASE_URL=http://127.0.0.1:PORT` with the actual port. For the website, set `STUDIO_PORT` before starting its server.

## Assessment modes

| Control | What happens |
| --- | --- |
| **Run assessment** | Choose the region and two non-overlapping date windows. Standard inference requires real Sentinel-1 and Sentinel-2 before and after. If radar acquisition fails and both optical images are ready, an explicit optical-only retry keeps the historical dates. |
| **Run live assessment** | Enter the event time in the device’s local time zone and the disaster type. The backend derives windows and checks actual capture times. Only post-event observations qualify for the after image. |
| **Open saved live result** | Leave time blank for the latest matching completed run, or enter its event time. Area and disaster type must match. |
| **Latest satellite imagery** | Inspect a Sentinel-2 crop without running AI. The viewer checks recent scenes for at least 90% usable area. An explicitly pinned local preview may be shown with its original capture date. |

A live run prefers paired observations. If only optical imagery is ready, it can use a synthetic radar placeholder with the original model. **Optical-only output is an unvalidated preview.** It has no operational severity or routing output. SAR-only inference requires a compatible validated model. The optional live monitor retries every 30 minutes while the screen stays open. Satellite passes and provider publication times determine when imagery becomes available.

## AI and GIS

1. **Discovery and selection.** Check local coverage, timestamps, band order and provenance. Search for missing inputs. Rank candidates within the selected area using the Sentinel-2 scene classification layer to screen cloud, shadow and other invalid pixels. Live runs recheck recent availability. Multiple catalogues can publish the same observation.
2. **Preprocessing.** Crop to the selected bounds, transform coordinate systems, align both dates on a shared grid, and preserve valid-data masks. Resampling onto a 4 m grid cannot recover detail below the satellite’s native resolution.
3. **Inference.** The [xBD-S12 model](https://arxiv.org/abs/2511.05461) uses pre/post inputs for building localisation and damage prediction. The registry checks sensor compatibility. With full-grid fallback enabled, invalid inputs receive temporary per-band midpoint values from checkpoint normalisation statistics. The output retains a validity mask and records the filled share. Masked pixels and class 99 are unknown.
4. **Building alignment.** Polygonise valid predictions and intersect them with mapped building footprints in a projected coordinate system. Assign the class with the greatest overlap. A small overlap can label a whole footprint. Without matching pixels, the original label stays unclassified. If footprints are unavailable, results may show raster regions instead of buildings.
5. **Roads and facilities.** Load OpenStreetMap roads and essential facilities, estimate debris buffers and adjust road weights near predicted damage. Where supported, select **Plan safe route** and choose an origin and destination. The route avoids modelled restrictions and penalises higher-risk links. Check real closures independently.
6. **Severity and publication.** Combine damage counts, network isolation and facility overlap by grid cell. Publish the resulting GeoJSON layers, totals, acquisition dates, source information, warnings and available preview images.

### Reading the results

- **Blue** means predicted intact. **Red** means predicted damaged, or includes assumed damage when the historical display option is enabled. **Grey** means unclassified.
- **Historical scenario.** New historical calculations count unclassified building footprints as damaged for totals, debris, severity and road risk. The display switch changes colours only. Original model labels remain available. Previously archived results retain their original calculations.
- **Live assessment.** Unknown buildings remain separate from damage calculations. Zero predicted damage does not establish safety.
- **Kashmir.** Three footprints had a damaged model label and 36 were unclassified. The historical scenario therefore shows 39 damaged. The nearby mapped motor road stops outside the selected area. Driving routes and road and facility totals are unavailable.
- **Imagery.** The basemap, published reference comparisons and model inputs can have different dates. Use the capture timestamps in the run metadata to identify actual observations.

### How the Studio report scores a cell

The [report code](backend/studio_report.py) assigns 2.5 points per damaged or minor-damage footprint, 6 per major-damage footprint and 12 per destroyed footprint. It multiplies by `1 + 0.6 × network isolation` and by 1.2 if an essential facility overlaps damage, then caps the score at 100. A hospital overlap or score of at least 65 gives Critical. Scores of at least 40 give High. Other cells with damage are Medium, cells with only intact structures are Low, and empty cells are Minimal. A building crossing cell boundaries can contribute to multiple cells. These are project heuristics, not verified emergency priorities.

## Project layout

| Directory | Contents |
| --- | --- |
| [backend](backend/) | API, assessment worker, imagery viewer, reporting, saved runs and routing |
| [website](website/) | MapLibre Studio and [research page](website/research.html) with three saved case studies |
| [lib](lib/) and [web](web/) | Flutter web client |
| [pipeline_update](pipeline_update/) | Acquisition providers, monitoring, preprocessing, inference, model registry, [training and benchmarking scripts](pipeline_update/scripts/) |
| [pipeline_main/backend](pipeline_main/backend/) | Footprint alignment, road graph, debris and severity engine |

New jobs are stored in `backend/assessment_runs/<run-id>/`. Inspect `status.json`, `worker.log`, `map.geojson` and the pipeline manifests when available. Published examples live separately in `backend/saved_runs/`. Keep runtime directories, local logs, model weights and credentials out of commits.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Saved result missing | Reset the preset. Use the historical or live button that matches the run. Clear the live time to find the latest matching example. |
| Missing Python modules | Check the worker import command above. Verify the server inherited the correct `ASSESSMENT_PYTHON`. |
| No usable after image | Check the event time zone and wait for a qualifying pass. For historical runs, widen the window without crossing the event. |
| Masked pixels | Check the scene masks and common coverage. Full-grid fallback can preserve processing coverage but cannot reconstruct missing observations. |
| Roads unavailable | Check connectivity and OpenStreetMap coverage. A partial AI map may be available even when severity cannot finish. |
| Stale UI or API | Restart both Python servers and refresh the page. Verify ports 8090 and 8092. |

## Focused checks

From the repository root after worker setup, run these checks without a full disaster job.

```powershell
python -m uv pip install --python .\pipeline_main\.venv\Scripts\python.exe pytest
$env:PYTHONPATH = "$PWD\backend;$PWD\pipeline_update;$PWD\pipeline_main\backend"
.\pipeline_main\.venv\Scripts\python.exe -m pytest backend/tests pipeline_update/tests/test_studio_assumption.py pipeline_update/tests/test_clear_preview.py pipeline_main/backend/tests/test_studio_masks.py -q
```

See [field notes and earlier runs](FIELD_NOTES.md) for historical failure cases. The research page reports label coverage across 2,864 mapped buildings. Establishing accuracy gains requires independently verified building outcomes.

## Model attribution and project contributions

- **Original research and models.** Olivier Dietrich et al., [The Potential of Copernicus Satellites for Disaster Response: Retrieving Building Damage from Sentinel-1 and Sentinel-2](https://arxiv.org/abs/2511.05461). The authors provide the [inference and training code](https://github.com/prs-eth/xbd-s12), [xBD-S12 dataset](https://zenodo.org/records/18960454) and [pretrained checkpoints](https://huggingface.co/collections/prs-eth/xbd-s12).
- **Studio integration.** This application runs the pretrained models on selected satellite scenes, aligns predictions with mapped building footprints and estimates road accessibility and local severity. The website and Flutter app expose these workflows and saved assessments. The original model training and published benchmark results belong to the research team.
- **Code license.** The adapted upstream code retains Olivier Dietrich’s MIT copyright and permission notices in [pipeline_main/LICENSE](pipeline_main/LICENSE) and [pipeline_update/LICENSE](pipeline_update/LICENSE). See the [citation instructions](pipeline_update/README.md#citation) for research use.

## Data and imagery credits

The project integrates the [upstream xBD-S12 work](pipeline_update/README.md) and retains its [licence](pipeline_update/LICENSE). Satellite observations include Copernicus Sentinel data. Map and footprint sources include [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) and [Microsoft Global ML Building Footprints](https://github.com/microsoft/GlobalMLBuildingFootprints). The Chashoti comparison panels come from [NRSC / ISRO](https://ndem.nrsc.gov.in/documents/Disaster_Document/2025/JK/jkflood50dsc21082025_1000hrs/jkflood50dsc21082025_1000hrs_vap1.pdf). Reference images are for visual comparison only. Source datasets and imagery retain their respective terms.
