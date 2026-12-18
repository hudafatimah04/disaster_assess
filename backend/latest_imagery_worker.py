"""Render a true-color Sentinel-2 preview from Earth Search or CDSE RGB bands."""
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from studio_report import optical_preview

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline_update"))

from shapely.geometry import box, mapping
from src.acquisition.providers.cdse_nrt import download_cdse_s2
from src.acquisition.providers.sentinel2_stac import download_sentinel2, search_sentinel2_scenes, inspect_s2_aoi_scl_coverage


RGB = ("B4", "B3", "B2")
RGB_ASSET_NAMES = (
    ("B04_10m", "B04", "B4", "red"),
    ("B03_10m", "B03", "B3", "green"),
    ("B02_10m", "B02", "B2", "blue"),
)


def rgb_assets(assets):
    selected = {}
    for band, names in zip(RGB, RGB_ASSET_NAMES):
        asset = next((assets[name] for name in names if name in assets), {})
        href = asset.get("href", "")
        s3 = (asset.get("alternate") or {}).get("s3", {}).get("href", "")
        if s3.startswith("s3://eodata/"):
            href = s3
        if href.startswith("/eodata/"):
            href = "s3://" + href.lstrip("/")
        url = urlsplit(href)
        if not (
            (url.scheme == "s3" and url.netloc == "eodata")
            or (url.scheme == "https" and url.hostname
                and url.hostname.endswith(".dataspace.copernicus.eu") and not url.username)
        ):
            raise ValueError("The selected scene has no downloadable Copernicus RGB bands.")
        selected[band] = {"href": href}
    return selected


def usable_percent(href, area):
    if not href:
        return 0
    return inspect_s2_aoi_scl_coverage(href, area, aoi_crs="EPSG:4326")["aoi_valid_percent"]


def cached_crop(provider, scene_id, bounds, render):
    # Refresh the catalogue, but never download the same verified crop twice.
    key = sha256(json.dumps([provider, scene_id, bounds]).encode()).hexdigest()
    path = Path(__file__).resolve().parent / "assessment_runs" / "preview_cache" / (key + ".json")
    try:
        previous = json.loads(path.read_text())
        if previous.get("skipped") or previous.get("valid_percent", 0) >= 90:
            return previous
    except (OSError, ValueError):
        pass
    result = render()
    if result.get("preview_png") or result.get("skipped"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result))
    return result


def render_preview(feature, captured, bounds):
    return cached_crop("CDSE", feature["id"], bounds, lambda: cdse_crop(feature, captured, bounds))


def cdse_crop(feature, captured, bounds):
    assets = feature.get("assets") or {}
    scl = next((assets[k] for k in ("SCL_20m", "SCL", "scl") if k in assets), None)
    if not scl:
        return {"skipped": True}
    href = rgb_assets({key: scl for key in RGB})["B4"]["href"]
    valid = usable_percent(href, mapping(box(*bounds)))
    if valid < 90:
        return {"skipped": True}
    west, south, east, north = bounds
    longitude = (west + east) / 2
    latitude = (south + north) / 2
    utm_zone = min(60, int((longitude + 180) / 6) + 1)
    if latitude > 84:
        epsg = 3413
    elif latitude < -80:
        epsg = 3031
    else:
        epsg = (32600 if latitude >= 0 else 32700) + utm_zone
    scene = {
        "id": "latest-sentinel-2",
        "acquisition_date": captured[:10],
        "acquisition_datetime_utc": captured,
        "band_assets": rgb_assets(feature.get("assets") or {}),
    }
    with TemporaryDirectory(prefix="sentinel2-preview-") as folder:
        source = download_cdse_s2(
            out_folder=folder, scene=scene, aoi=mapping(box(*bounds)),
            bands=RGB, crs=f"EPSG:{epsg}",
        )
        preview = Path(folder) / "preview.png"
        optical_preview(source, preview, bounds)
        return {"preview_png": base64.b64encode(preview.read_bytes()).decode("ascii"), "valid_percent": valid}


def earth_search_preview(bounds, start, end):
    area = mapping(box(*bounds))
    scenes = search_sentinel2_scenes(
        start_date=start[:10], end_date=end[:10], aoi=area,
        aoi_crs="EPSG:4326", bands=list(RGB), sort_direction="desc", cloud_cover_max=None, max_results=60,
    )
    for scene in sorted(scenes, key=lambda item: item["acquisition_datetime_utc"] or item["acquisition_date"], reverse=True):
        try:
            def render():
                valid = usable_percent((scene.get("scl_asset") or {}).get("href"), area)
                if valid < 90:
                    return {"skipped": True}
                return earth_crop(scene, area, bounds, valid)["scene"]
            result = cached_crop("Earth Search", scene["id"], bounds, render)
            if result.get("preview_png"):
                return {"scene": result}
        except (OSError, ValueError, RuntimeError):
            continue
    return {"skipped": True}


def earth_crop(scene, area, bounds, valid):
    with TemporaryDirectory(prefix="sentinel2-preview-") as folder:
        source = download_sentinel2(
            out_folder=folder, date=scene["acquisition_date"], scene=scene,
            aoi=area, aoi_crs="EPSG:4326", bands=list(RGB),
        )
        preview = Path(folder) / "preview.png"
        optical_preview(source, preview, bounds)
        return {"scene": {
            "id": scene["id"],
            "captured_at": scene["acquisition_datetime_utc"] or scene["acquisition_date"],
            "preview_png": base64.b64encode(preview.read_bytes()).decode("ascii"),
            "provider": "Earth Search", "valid_percent": valid,
        }}


if __name__ == "__main__":
    use_earth_search = sys.argv[1:] == ["earth-search"]
    try:
        request = json.load(sys.stdin)
        result = (earth_search_preview(**request) if use_earth_search
                  else render_preview(**request))
        print(json.dumps(result))
    except (OSError, ValueError, ImportError):
        provider = "Earth Search" if use_earth_search else "CDSE"
        print(json.dumps({"error": f"Could not retrieve a cropped image from {provider}. Check raster access and the assessment Python environment."}))
