"""Local administrator API for runs of the existing AI and severity pipeline."""
import json
import os
import subprocess
import sys
import threading
import time
from datetime import date
from pathlib import Path
from uuid import UUID, uuid4

from live_routing import calculate_safe_route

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


def run_worker(folder):
    try:
        venv = MAIN / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        python = os.environ.get("ASSESSMENT_PYTHON") or (str(venv) if venv.is_file() else sys.executable)
        with (folder / "worker.log").open("w", encoding="utf-8") as log:
            outcome = subprocess.run(
                [python, "-u", str(ROOT / "assessment_worker.py"), str(MAIN), str(folder)],
                cwd=MAIN, stdout=log, stderr=subprocess.STDOUT,
            )
        status = read(folder / "status.json")
        if outcome.returncode or status["state"] != "complete":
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
            if read(status_file).get("state") != "complete" or not (folder / "map.geojson").is_file():
                continue
            previous = read(folder / "request.json")
            if all(previous.get(key) == config[key] for key in fields):
                matching.append((status_file.stat().st_mtime, UUID(folder.name).hex))
        except (OSError, TypeError, ValueError):
            continue
    return max(matching)[1] if matching else None


def start(payload):
    if not isinstance(payload, dict):
        raise ValueError("Send an assessment object.")
    windows = [payload["before"], payload["after"]]
    if any(not isinstance(window, list) or len(window) != 2 for window in windows):
        raise ValueError("Choose a start and end date for both imagery windows.")
    first, second, third, fourth = (date.fromisoformat(value) for window in windows for value in window)
    if not first <= second < third <= fourth <= date.today():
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
        "earth_engine_project": os.environ.get("ASSESSMENT_EE_PROJECT") or None,
        "local_data_dirs": [str(Path(p).resolve()) for p in os.environ.get("ASSESSMENT_LOCAL_DATA", "").split(os.pathsep) if p],
    }
    config["local_data_dirs"].extend(str(path.resolve()) for path in SAVED.glob("*/imagery") if path.is_dir())
    if payload.get("saved_only") is True:
        saved_id = find_saved_assessment(config)
        if saved_id is None:
            raise ValueError("No finished result matches this region and dates. Run an assessment first.")
        return {"id": saved_id, "saved": True}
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
    return calculate_safe_route(
        read(map_path),
        payload.get("origin"),
        payload.get("destination"),
    )


def dispatch(handler, path, payload):
    if handler.client_address[0] not in ("127.0.0.1", "::1"):
        raise PermissionError("The administrator runner is available on this computer only.")
    origin = handler.headers.get("Origin")
    if origin:
        from urllib.parse import urlsplit
        if urlsplit(origin).hostname not in ("localhost", "127.0.0.1", "::1"):
            raise PermissionError("Open the administrator app on localhost.")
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
        if status.is_file() and len(parts) == 4 and parts[3] == "map":
            result = folder / "map.geojson"
            if result.is_file():
                handler.send_json(read(result))
                return
    handler.send_json({"error": "Assessment or result not found."}, 404)
