"""On-demand Sentinel-2 scene previews from the Copernicus catalog.

The STAC endpoint, collection and timestamp normalization come from the
team's updated src/acquisition/providers/cdse_nrt.py.
"""
import json
import time
import subprocess
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

UTC = timezone.utc
CDSE_STAC_SEARCH_URL = "https://stac.dataspace.copernicus.eu/v1/search"
CDSE_S2_COLLECTION = "sentinel-2-l2a"
PRODUCTS_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"


def _to_iso_utc(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC).isoformat().replace("+00:00", "Z")


def read_catalog(request):
    with urlopen(request, timeout=7) as response:
        return json.load(response)


def odata_scenes(ring, start, end):
    polygon = ",".join(f"{lon} {lat}" for lon, lat in ring)
    filters = (
        "Collection/Name eq 'SENTINEL-2' and contains(Name,'MSIL2A')"
        f" and ContentDate/Start ge {start} and ContentDate/Start le {end}"
        f" and OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(({polygon}))')"
    )
    query = urlencode({"$filter": filters, "$orderby": "ContentDate/Start desc",
                       "$top": 40})
    products = read_catalog(PRODUCTS_URL + "?" + query).get("value", [])
    return [
        {"id": product["Name"], "properties": {"datetime": product["ContentDate"]["Start"]}}
        for product in products
    ]


def crop_scene(feature, captured, bounds, python, timeout=90):
    if not feature.get("assets"):
        scene_id = quote(feature["id"].removesuffix(".SAFE"), safe="")
        item_url = f"https://stac.dataspace.copernicus.eu/v1/collections/{CDSE_S2_COLLECTION}/items/{scene_id}"
        try:
            feature = read_catalog(item_url)
        except (OSError, ValueError):
            return {"error": "Scene found, but Copernicus did not return its downloadable RGB bands."}
    worker = Path(__file__).with_name("latest_imagery_worker.py")
    try:
        result = subprocess.run(
            [python, "-B", str(worker)], input=json.dumps({
                "feature": feature, "captured": captured, "bounds": bounds,
            }), capture_output=True, text=True, timeout=timeout, check=True,
        )
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        return {"error": "The Sentinel-2 crop timed out. Try a smaller selected region and retry."}
    except (OSError, ValueError, subprocess.CalledProcessError):
        return {"error": "The Sentinel-2 crop worker could not run. Check the assessment Python environment."}


def latest_imagery(payload, python):
    if not isinstance(payload, dict) or not isinstance(payload.get("bounds"), list) or len(payload["bounds"]) != 4:
        raise ValueError("Select a region with two map corners.")
    try:
        west, south, east, north = map(float, payload["bounds"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Select a valid map region.") from exc
    if not (-180 <= west < east <= 180 and -85 <= south < north <= 85):
        raise ValueError("Select a valid map region.")
    if east - west > 0.15 or north - south > 0.15:
        raise ValueError("Select an area up to 0.15 degrees per side for the image crop.")
    now = datetime.now(UTC)
    requested = now.isoformat(timespec="seconds").replace("+00:00", "Z")
    # Only the explicitly pinned crop bypasses catalogue discovery.
    pin = Path(__file__).resolve().parent / "assessment_runs" / "preview_cache" / "kashmir-pinned.json"
    if pin.is_file() and payload.get("refresh") is not True:
        try:
            saved = json.loads(pin.read_text(encoding="utf-8"))
            if saved["bounds"] == [west, south, east, north]:
                scene = saved["scene"]
                if scene.get("preview_png") and scene.get("valid_percent", 0) >= 90:
                    return {"requested_at": requested, "scene": scene, "cached": True}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
    start = (now - timedelta(days=30)).isoformat(timespec="seconds").replace("+00:00", "Z")
    worker = Path(__file__).with_name("latest_imagery_worker.py")
    try:
        result = subprocess.run(
            [python, "-B", str(worker), "earth-search"],
            input=json.dumps({"bounds": [west, south, east, north], "start": start, "end": requested}),
            capture_output=True, text=True, timeout=55, check=True,
        )
        earth_search = json.loads(result.stdout)
        if "scene" in earth_search:
            return {"requested_at": requested, **earth_search}
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    ring = [[west, south], [east, south], [east, north], [west, north], [west, south]]
    query = {
        "collections": [CDSE_S2_COLLECTION],
        "intersects": {"type": "Polygon", "coordinates": [ring]},
        "datetime": f"{start}/{requested}",
        "limit": 60,
        "sortby": [{"field": "properties.datetime", "direction": "desc"}],
    }
    try:
        features = read_catalog(Request(CDSE_STAC_SEARCH_URL, json.dumps(query).encode("utf-8"),
                                        {"Content-Type": "application/json"})).get("features", [])
    except (OSError, ValueError):
        try:
            features = odata_scenes(ring, start, requested)
        except (OSError, ValueError, KeyError) as exc:
            raise OSError("The Earth Search download and Copernicus fallback did not complete. Check your connection and retry.") from exc
    scenes = []
    for feature in features:
        properties = feature.get("properties") or {}
        captured = _to_iso_utc(properties.get("datetime") or properties.get("start_datetime"))
        if captured and feature.get("id"):
            scenes.append((captured, feature))
    if not scenes:
        return {"requested_at": requested, "scene": None}
    deadline = time.monotonic() + 85
    for captured, feature in sorted(scenes, key=lambda scene: datetime.fromisoformat(scene[0]), reverse=True):
        if time.monotonic() > deadline:
            break
        preview = crop_scene(feature, captured, [west, south, east, north], python, max(1, deadline - time.monotonic()))
        if preview.get("preview_png") and preview.get("valid_percent", 0) >= 90:
            return {"requested_at": requested, "scene": {
                "id": feature["id"], "captured_at": captured, "provider": "Copernicus",
                "preview_png": preview["preview_png"], "valid_percent": preview["valid_percent"],
            }}
    return {"requested_at": requested, "scene": None}

