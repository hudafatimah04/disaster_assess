"""Local administrator API for runs of the existing AI and severity pipeline."""
import json
import math
from functools import lru_cache
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import Request, urlopen
import os
import subprocess
import sys
import threading
import time
from datetime import date, datetime, timezone, timedelta
from pathlib import Path
from uuid import UUID, uuid4

from live_routing import calculate_safe_route
from latest_imagery import latest_imagery

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "assessment_runs"
SAVED = ROOT / "saved_runs"
BUNDLED_MAIN = ROOT.parent / "pipeline_main"
LEGACY_MAIN = ROOT.parents[1] / "Disaster-Management-System--main" / "Disaster-Management-System--main"
MAIN = Path(os.environ.get("ASSESSMENT_MAIN", str(BUNDLED_MAIN if BUNDLED_MAIN.is_dir() else LEGACY_MAIN))).resolve()
LOCK = threading.Lock()
ACTIVE = set()


def save(path, value):
    staging = path.with_name(f"{path.stem}.{uuid4().hex}.tmp")
    try:
        staging.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
        for attempt in range(5):
            try:
                staging.replace(path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.1 * (2 ** attempt))
    finally:
        staging.unlink(missing_ok=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def assessment_python():
    venv = MAIN / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    legacy_venv = LEGACY_MAIN / venv.relative_to(MAIN)
    interpreter = next((str(path) for path in (venv, legacy_venv) if path.is_file()), sys.executable)
    return os.environ.get("ASSESSMENT_PYTHON") or interpreter


def run_worker(folder):
    try:
        with (folder / "worker.log").open("w", encoding="utf-8") as log:
            outcome = subprocess.run(
                [assessment_python(), "-B", "-u", str(ROOT / "assessment_worker.py"), str(MAIN), str(folder)],
                cwd=MAIN, stdout=log, stderr=subprocess.STDOUT,
            )
        status = read(folder / "status.json")
        if outcome.returncode or status["state"] not in ("complete", "waiting"):
            if status["state"] != "failed":
                save(folder / "status.json", {**status, "state": "failed",
                     "message": "The assessment worker stopped. See worker.log in the run folder."})
    except OSError as error:
        save(folder / "status.json", {"state": "failed", "step": 0, "message": str(error)})
    finally:
        with LOCK:
            ACTIVE.discard(folder.name)


def find_saved_assessment(config):
    fields = ("location", "disaster_type", "aoi", "aoi_crs", "pre_date_range", "post_date_range")
    matching = []
    for status_file in [*RUNS.glob("*/status.json"), *SAVED.glob("*/status.json")]:
        folder = status_file.parent
        try:
            state = read(status_file).get("state")
            if (state != "complete" and not (state == "failed" and folder.parent == SAVED)) or not (folder / "map.geojson").is_file():
                continue
            previous = read(folder / "request.json")
            if previous.get("sensor_mode", "paired") != config.get("sensor_mode", "paired"):
                continue
            # Saved previews remain discoverable after the rolling post window changes.
            keys = fields[:-1] if config.get("sensor_mode") == "optical_pair" else fields
            if config.get("sensor_mode") == "auto_best_available":
                if state != "complete" or not previous.get("event_time_utc"):
                    continue
                requested = config.get("event_time_utc")
                if requested and datetime.fromisoformat(previous["event_time_utc"]) != datetime.fromisoformat(requested):
                    continue
                keys = ("aoi", "aoi_crs", "disaster_type")
            elif previous.get("event_time_utc"):
                continue
            if all(previous.get(key) == config[key] for key in keys):
                matching.append((state == "complete", read(folder / "map.geojson").get("studio_report_version", 0),
                                 status_file.stat().st_mtime, UUID(folder.name).hex))
        except (OSError, TypeError, ValueError):
            continue
    return max(matching)[3] if matching else None


def earth_engine_project():
    project = os.environ.get("ASSESSMENT_EE_PROJECT", "").strip()
    if project:
        return project
    local_config = ROOT.parent / ".env.ee-project"
    try:
        return local_config.read_text(encoding="utf-8-sig").strip() or None
    except FileNotFoundError:
        return None


def start(payload):
    if not isinstance(payload, dict):
        raise ValueError("Send an assessment object.")
    if payload.get("optical_retry"):
        parent = RUNS / UUID(str(payload["optical_retry"])).hex
        status = read(parent / "status.json")
        config = read(parent / "request.json")
        if status.get("state") != "failed" or not status.get("optical_retry") or config["sensor_mode"] != "paired":
            raise ValueError("This run is not eligible for an optical-only retry.")
        config.update(sensor_mode="optical_pair", allow_unvalidated_sar_placeholder=True,
                      allow_masked_pixels=True, force_full_predictions=False, earth_engine_project=None)
        return launch(config)
    mode = payload.get("sensor_mode", "paired")
    if mode not in ("paired", "optical_pair", "sar_pair", "live"):
        raise ValueError("Unsupported sensor mode.")
    live = mode == "live"
    if live and payload.get("saved_only") is True:
        raw = payload.get("event_time_utc")
        if raw and (not isinstance(raw, str) or datetime.fromisoformat(raw).tzinfo is None):
            raise ValueError("Choose a valid event time or clear it for the latest saved run.")
        saved_id = find_saved_assessment({
            "sensor_mode": "auto_best_available", "event_time_utc": raw,
            "disaster_type": str(payload.get("type") or "disaster")[:60],
            "aoi": payload.get("bounds"), "aoi_crs": "EPSG:4326",
        })
        if saved_id is None:
            raise ValueError("No saved live result matches. Check the selected area and type, or clear the event time.")
        return {"id": saved_id, "saved": True}
    recent = mode == "optical_pair" and not live
    windows = [payload.get("before"), payload.get("after")]
    if live:
        raw = payload.get("event_time_utc")
        if not isinstance(raw, str) or "T" not in raw:
            raise ValueError("Enter the disaster date and time, including the time zone.")
        event = datetime.fromisoformat(raw)
        if event.tzinfo is None:
            raise ValueError("The disaster time must include a UTC offset.")
        event = event.astimezone(timezone.utc)
        now = datetime.now(timezone.utc)
        if event >= now:
            raise ValueError("The disaster must be in the past.")
        day = event.date()
        windows = [[(day - timedelta(days=30)).isoformat(), (day - timedelta(days=1)).isoformat()],
                   [day.isoformat(), now.date().isoformat()]]
        mode = "auto_best_available"
    elif recent:
        today = date.today()
        start_day = max(today - timedelta(days=29), date.fromisoformat(windows[0][1]) + timedelta(days=1))
        windows[1] = [start_day.isoformat(), today.isoformat()]
    if any(not isinstance(window, list) or len(window) != 2 for window in windows):
        raise ValueError("Choose a start and end date for both imagery windows.")
    first, second, third, fourth = (date.fromisoformat(value) for window in windows for value in window)
    if not first <= second < third <= fourth <= (now.date() if live else date.today()):
        raise ValueError("The before window must end before the after window starts, and dates must be in the past.")
    west, south, east, north = (float(value) for value in payload["bounds"])
    if not (-180 <= west < east <= 180 and -80 <= south < north <= 80):
        raise ValueError("Select two distinct corners of a valid area.")
    if east - west > 0.15 or north - south > 0.15:
        raise ValueError("Choose a smaller area, up to 0.15 degrees per side, for this local runner.")
    config = {
        "location": str(payload.get("location") or "Selected area")[:120],
        "disaster_type": str(payload.get("type") or "disaster")[:60],
        "aoi": [west, south, east, north], "aoi_crs": "EPSG:4326",
        "pre_date_range": [first.isoformat(), second.isoformat()],
        "post_date_range": [third.isoformat(), fourth.isoformat()],
        "sensor_mode": mode,
        "selection_policy": "latest_valid" if recent else "clearest_then_midpoint",
        "allow_unvalidated_sar_placeholder": recent,
        "allow_masked_pixels": recent,
        "force_full_predictions": not recent and payload.get("force_full_predictions", True) is True,
        "max_cloud_cover": 100.0,  # Whole tile. Enforce the threshold on the selected area.
        "min_aoi_valid_percent": 90.0,
        "s1_provider": "gee",
        "s2_provider": os.environ.get("ASSESSMENT_S2_PROVIDER", "earth-search"),
        "earth_engine_project": earth_engine_project() if not recent else None,
        "local_data_dirs": [str(Path(p).resolve()) for p in os.environ.get("ASSESSMENT_LOCAL_DATA", "").split(os.pathsep) if p],
    }
    if live:
        config.update(event_time_utc=event.isoformat(), selection_policy="latest_valid",
                      s2_provider=os.environ.get("ASSESSMENT_S2_PROVIDER", "auto"))
    config["local_data_dirs"].extend(str(path.resolve()) for path in SAVED.glob("*/imagery") if path.is_dir())
    if payload.get("saved_only") is True:
        saved_id = find_saved_assessment(config)
        if saved_id is None:
            raise ValueError("No finished result matches this region and dates. Run an assessment first.")
        return {"id": saved_id, "saved": True}
    return launch(config)


def launch(config):
    with LOCK:
        if ACTIVE:
            raise ValueError("An assessment is already running on this computer.")
        folder = RUNS / uuid4().hex
        folder.mkdir(parents=True)
        config["output_dir"] = str(folder / "pipeline")
        save(folder / "request.json", config)
        save(folder / "status.json", {"state": "running", "step": 0, "message": "Checking Python and pipeline dependencies."})
        ACTIVE.add(folder.name)
        threading.Thread(target=run_worker, args=(folder,), daemon=True).start()
    return {"id": folder.name}


def route_assessment(assessment_id, payload):
    run_id = UUID(assessment_id).hex
    folder = RUNS / run_id
    if not (folder / "status.json").is_file():
        folder = SAVED / run_id
    status_path = folder / "status.json"
    map_path = folder / "map.geojson"
    if not status_path.is_file() or not map_path.is_file():
        raise FileNotFoundError("Assessment or map result not found.")
    if read(status_path).get("state") != "complete":
        raise ValueError("Routes are available only for completed assessments.")
    if not isinstance(payload, dict):
        raise ValueError("Send origin and destination coordinates.")
    result = read(map_path)
    if result.get("experimental"):
        raise ValueError("Experimental previews cannot be used for routing.")
    if result.get("routing_unavailable"):
        raise ValueError(result["routing_unavailable"])
    return calculate_safe_route(
        result,
        payload.get("origin"),
        payload.get("destination"),
    )


@lru_cache(maxsize=32)
def nearby_hospitals(lat, lon, radius):
    area = f"(around:{radius},{lat},{lon})"
    query = (f'[out:json][timeout:8];(nwr["amenity"="hospital"]{area};'
             f'nwr["healthcare"="hospital"]{area};);out center;')
    for host in ("https://overpass-api.de", "https://overpass.kumi.systems"):
        request = Request(host + "/api/interpreter?" + urlencode({"data": query}),
                          headers={"User-Agent": "DisasterAssessmentStudio/1.0"})
        try:
            with urlopen(request, timeout=9) as response:
                elements = json.load(response)["elements"]
            break
        except (OSError, ValueError, KeyError):
            continue
    else:
        raise OSError("Nearby hospital lookup is temporarily unavailable.")
    hospitals = []
    for entry in elements:
        point = entry.get("center", entry)
        if "lat" not in point or "lon" not in point:
            continue
        distance = 111.2 * math.hypot(point["lat"] - lat,
                                     (point["lon"] - lon) * math.cos(math.radians(lat)))
        hospitals.append({"name": entry.get("tags", {}).get("name") or "Unnamed hospital",
                          "lat": point["lat"], "lon": point["lon"], "distance_km": round(distance, 1)})
    return sorted(hospitals, key=lambda item: item["distance_km"])[:8]


def send_preview(handler, image, mime):
    content = image.read_bytes()
    handler.send_response(200)
    handler.send_header("Content-Type", mime)
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Content-Length", str(len(content)))
    handler.end_headers()
    handler.wfile.write(content)


def dispatch(handler, path, payload):
    if handler.client_address[0] not in ("127.0.0.1", "::1"):
        raise PermissionError("The administrator runner is available on this computer only.")
    origin = handler.headers.get("Origin")
    if origin:
        if urlsplit(origin).hostname not in ("localhost", "127.0.0.1", "::1"):
            raise PermissionError("Open the administrator app on localhost.")
    if handler.command == "GET" and path == "/admin/assessment-modes":
        handler.send_json({"modes": ["paired", "optical_pair", "sar_pair"], "recent_imagery": True, "live": True})
        return
    if handler.command == "POST" and path == "/admin/latest-imagery":
        handler.send_json(latest_imagery(payload, assessment_python()))
        return
    if handler.command == "GET" and path in (
        "/admin/reference/venezuela-earthquakes-2026/skysat-before.jpg",
        "/admin/reference/venezuela-earthquakes-2026/skysat-after.jpg",
    ):
        image = SAVED / "venezuela-earthquakes-2026" / "imagery" / path.rsplit("/", 1)[-1]
        if image.is_file():
            send_preview(handler, image, "image/jpeg")
        else:
            handler.send_json({"error": "Reference image unavailable."}, 404)
        return
    if path == "/admin/hospitals" and handler.command == "GET":
        value = parse_qs(urlsplit(handler.path).query).get("bounds", [""])[0]
        west, south, east, north = map(float, value.split(","))
        if not (-180 <= west < east <= 180 and -80 <= south < north <= 80
                and east - west <= .16 and north - south <= .16):
            raise ValueError("Choose a valid assessment area.")
        lat, lon = round((south + north) / 2, 5), round((west + east) / 2, 5)
        radius = max(6000, round(55600 * math.hypot(east - west, north - south)) + 4000)
        handler.send_json({"hospitals": nearby_hospitals(lat, lon, radius)})
        return
    if path == "/admin/assessments" and handler.command == "POST":
        handler.send_json(start(payload), 202)
        return
    parts = path.strip("/").split("/")
    if (
        handler.command == "POST"
        and len(parts) == 4
        and parts[0] == "admin"
        and parts[1] == "assessments"
        and parts[3] == "route"
    ):
        try:
            result = route_assessment(parts[2], payload)
        except FileNotFoundError as error:
            handler.send_json({"error": str(error)}, 404)
        except (ValueError, KeyError, TypeError) as error:
            handler.send_json({"error": str(error)}, 400)
        else:
            handler.send_json(result, 200 if result["status"] == "SUCCESS" else 422)
        return
    if handler.command == "GET" and path.startswith("/admin/assessments/"):
        folder = RUNS / UUID(parts[2]).hex
        if not (folder / "status.json").is_file():
            folder = SAVED / folder.name
        status = folder / "status.json"
        if status.is_file() and len(parts) == 3:
            value = read(status)
            with LOCK:
                if value["state"] == "running" and folder.name not in ACTIVE:
                    value = {**value, "state": "failed", "message": "Server stopped during this run. Start a new assessment."}
            handler.send_json(value)
            return
        preview_types = {
            "isro-before.png": "image/png",
            "isro-after.png": "image/png",
            "optical-before.png": "image/png",
            "optical-after.png": "image/png",
            "maxar-before.webp": "image/webp",
            "maxar-after.webp": "image/webp",
            "maxar-before.jpg": "image/jpeg",
            "maxar-after.jpg": "image/jpeg",
            "maxar-before.png": "image/png",
            "maxar-after.png": "image/png",
            "skysat-before.jpg": "image/jpeg",
            "skysat-after.jpg": "image/jpeg",
        }
        if status.is_file() and len(parts) == 4 and parts[3] in preview_types:
            filename = parts[3]
            if filename.startswith(("maxar-", "skysat-", "isro-")):
                image = SAVED / folder.name / "imagery" / filename
            else:
                image = folder / filename
                if not image.is_file():
                    image = SAVED / folder.name / filename
            if image.is_file():
                send_preview(handler, image, preview_types[filename])
                return
        if status.is_file() and len(parts) == 4 and parts[3] == "map":
            result = folder / "map.geojson"
            if result.is_file():
                handler.send_json(read(result))
                return
    handler.send_json({"error": "Assessment or result not found."}, 404)
