"""Copernicus Data Space Ecosystem (CDSE) near-real-time STAC provider for Sentinel-1 & Sentinel-2."""

from __future__ import annotations

import configparser
from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
from pyproj import CRS, Transformer
import requests
from shapely.geometry import box, mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as transform_geometry

from src.constants import S1_BANDS, S2_BANDS

UTC = timezone.utc

try:
    import rasterio
    from rasterio.warp import Resampling, reproject
except ImportError:  # pragma: no cover - optional in lightweight test environments
    rasterio = None
    Resampling = None
    reproject = None


CDSE_STAC_SEARCH_URL = "https://stac.dataspace.copernicus.eu/v1/search"
CDSE_TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
)
CDSE_S1_COLLECTION = "sentinel-1-grd"
CDSE_S2_COLLECTION = "sentinel-2-l2a"

_S2_ASSET_ALIASES: dict[str, tuple[str, ...]] = {
    "B1": ("B01_60m", "B01", "B1", "coastal"),
    "B2": ("B02_10m", "B02", "B2", "blue"),
    "B3": ("B03_10m", "B03", "B3", "green"),
    "B4": ("B04_10m", "B04", "B4", "red"),
    "B5": ("B05_20m", "B05", "B5", "rededge1"),
    "B6": ("B06_20m", "B06", "B6", "rededge2"),
    "B7": ("B07_20m", "B07", "B7", "rededge3"),
    "B8": ("B08_10m", "B08", "B8", "nir"),
    "B8A": ("B8A_20m", "B8A", "nir08"),
    "B9": ("B09_60m", "B09", "B9", "nir09"),
    "B11": ("B11_20m", "B11", "swir16"),
    "B12": ("B12_20m", "B12", "swir22"),
}
_SCL_ALIASES: tuple[str, ...] = ("SCL_20m", "SCL", "scl")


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
        return None
    return parsed.astimezone(UTC).isoformat().replace("+00:00", "Z")


def load_cdse_credentials() -> dict[str, str | None]:
    """Read CDSE OAuth/S3 credentials from environment variables or optional `.s5cfg`."""
    values = {}
    config = Path(__file__).resolve().parents[4] / ".env.cdse"
    if config.is_file():
        for line in config.read_text(encoding="utf-8-sig").splitlines():
            key, _, value = line.partition("=")
            if key.strip() in {"CDSE_S3_ACCESS_KEY", "CDSE_S3_SECRET_KEY"}:
                values[key.strip()] = value.strip()
    s3_access = os.environ.get("CDSE_S3_ACCESS_KEY") or values.get("CDSE_S3_ACCESS_KEY")
    s3_secret = os.environ.get("CDSE_S3_SECRET_KEY") or values.get("CDSE_S3_SECRET_KEY")
    s5cfg_path = Path(os.environ.get("CDSE_S5CFG_PATH") or (Path.home() / ".s5cfg"))
    if (not s3_access or not s3_secret) and s5cfg_path.is_file():
        parser = configparser.ConfigParser()
        try:
            parser.read(s5cfg_path, encoding="utf-8")
            section = "default" if parser.has_section("default") else (parser.sections()[0] if parser.sections() else None)
            if section:
                s3_access = s3_access or parser.get(section, "aws_access_key_id", fallback=None)
                s3_secret = s3_secret or parser.get(section, "aws_secret_access_key", fallback=None)
        except Exception:
            pass

    return {
        "access_token": os.environ.get("CDSE_ACCESS_TOKEN"),
        "username": os.environ.get("CDSE_USERNAME"),
        "password": os.environ.get("CDSE_PASSWORD"),
        "s3_access_key": s3_access,
        "s3_secret_key": s3_secret,
    }


def has_cdse_auth() -> bool:
    """Return True if CDSE bearer or S3 credentials are configured."""
    creds = load_cdse_credentials()
    return bool(
        creds["access_token"]
        or (creds["username"] and creds["password"])
        or (creds["s3_access_key"] and creds["s3_secret_key"])
    )


def get_cdse_bearer_token(
    *,
    timeout: float = 20.0,
    http_post: Callable[..., Any] | None = None,
) -> str | None:
    """Return a CDSE bearer token from env or OAuth password grant."""
    creds = load_cdse_credentials()
    if creds["access_token"]:
        return creds["access_token"]
    if not (creds["username"] and creds["password"]):
        return None
    post_fn = http_post or requests.post
    resp = post_fn(
        CDSE_TOKEN_URL,
        data={
            "client_id": "cdse-public",
            "username": creds["username"],
            "password": creds["password"],
            "grant_type": "password",
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    return payload.get("access_token")


def _aoi_to_wgs84_geojson(aoi: BaseGeometry | dict[str, Any] | list[float] | tuple[float, ...], aoi_crs: str = "EPSG:4326") -> tuple[BaseGeometry, dict[str, Any]]:
    if isinstance(aoi, (list, tuple)) and len(aoi) == 4:
        geom = box(float(aoi[0]), float(aoi[1]), float(aoi[2]), float(aoi[3]))
    elif isinstance(aoi, dict):
        geom = shape(aoi)
    else:
        geom = aoi
    if CRS.from_user_input(aoi_crs).to_epsg() != 4326:
        transformer = Transformer.from_crs(aoi_crs, "EPSG:4326", always_xy=True)
        geom = transform_geometry(transformer.transform, geom)
    return geom, mapping(geom)


def asset_environment(href):
    """Scope EOData credentials to Copernicus assets only."""
    from contextlib import nullcontext
    if not str(href).lower().startswith("s3://eodata/"):
        return nullcontext()
    from rasterio.session import AWSSession
    credentials = load_cdse_credentials()
    if not (credentials["s3_access_key"] and credentials["s3_secret_key"]):
        raise ValueError("CDSE EOData requires CDSE_S3_ACCESS_KEY and CDSE_S3_SECRET_KEY.")
    session = AWSSession(aws_access_key_id=credentials["s3_access_key"],
                         aws_secret_access_key=credentials["s3_secret_key"], region_name="default")
    return rasterio.Env(session=session, AWS_S3_ENDPOINT="eodata.dataspace.copernicus.eu",
                        AWS_VIRTUAL_HOSTING="FALSE", AWS_HTTPS="YES")


def _resolve_asset(assets: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any] | None:
    for key in names:
        asset = assets.get(key)
        if isinstance(asset, dict) and asset.get("href"):
            alternate = (asset.get("alternate") or {}).get("s3") or {}
            href = alternate.get("href") or asset["href"]
            if href.startswith("/eodata/"):
                href = "s3://" + href.lstrip("/")
            return {"key": key, "href": href, "alternate": asset.get("alternate")}
    return None


def _normalize_cdse_feature(
    feature: dict[str, Any],
    *,
    collection: str,
    aoi_wgs84: BaseGeometry,
) -> dict[str, Any]:
    props = feature.get("properties") or {}
    assets = feature.get("assets") or {}
    acq_utc = _to_iso_utc(props.get("datetime") or props.get("start_datetime"))
    acq_date = acq_utc[:10] if acq_utc else None
    created_utc = _to_iso_utc(props.get("created"))
    updated_utc = _to_iso_utc(props.get("updated"))

    coverage_pct = 0.0
    if feature.get("geometry") and not aoi_wgs84.is_empty and aoi_wgs84.area > 0:
        try:
            scene_geom = shape(feature["geometry"])
            coverage_pct = round(
                min(100.0, 100.0 * scene_geom.intersection(aoi_wgs84).area / aoi_wgs84.area),
                2,
            )
        except Exception:
            coverage_pct = 0.0

    orbit_dir = props.get("sat:orbit_state")
    if isinstance(orbit_dir, str):
        orbit_dir = orbit_dir.upper()

    band_assets: dict[str, dict[str, Any]] = {}
    scl_asset = None
    if collection == CDSE_S2_COLLECTION:
        for band in S2_BANDS:
            resolved = _resolve_asset(assets, _S2_ASSET_ALIASES.get(band, (band,)))
            if resolved:
                band_assets[band] = resolved
        scl_asset = _resolve_asset(assets, _SCL_ALIASES)
    else:
        for band in S1_BANDS:
            resolved = _resolve_asset(assets, (band, band.lower()))
            if resolved:
                band_assets[band] = resolved

    return {
        "id": feature.get("id"),
        "geometry": feature.get("geometry"),
        "provider": "cdse",
        "collection": collection,
        "acquisition_date": acq_date,
        "acquisition_datetime_utc": acq_utc,
        "catalog_created_utc": created_utc,
        "catalog_updated_utc": updated_utc,
        "cloud_coverage": props.get("eo:cloud_cover"),
        "relative_orbit": props.get("sat:relative_orbit"),
        "orbit_direction": orbit_dir,
        "timeliness": props.get("product:timeliness") or props.get("timeliness"),
        "aoi_coverage_percent": coverage_pct,
        "band_assets": band_assets,
        "scl_asset": scl_asset,
        "assets": assets,
    }


def search_cdse_scenes(
    *,
    collection: str,
    start_date: str,
    end_date: str,
    aoi: BaseGeometry | dict[str, Any],
    aoi_crs: str = "EPSG:4326",
    max_results: int = 50,
    cloud_cover_max: float | None = None,
    orbit_number: int | None = None,
    direction: str | None = None,
    sort_direction: str = "desc",
    timeliness: str | None = None,
    timeout: float = 25.0,
    http_post: Callable[..., Any] | None = None,
) -> list[dict[str, Any]]:
    """Query CDSE STAC `/v1/search` and return normalized candidate scene records."""
    aoi_wgs84, aoi_geojson = _aoi_to_wgs84_geojson(aoi, aoi_crs=aoi_crs)
    sort_dir = "desc" if str(sort_direction).lower() == "desc" else "asc"
    payload: dict[str, Any] = {
        "collections": [collection],
        "intersects": aoi_geojson,
        "datetime": f"{start_date}T00:00:00Z/{end_date}T23:59:59Z",
        "limit": int(max_results),
        "sortby": [{"field": "properties.datetime", "direction": sort_dir}],
    }
    query: dict[str, Any] = {}
    if cloud_cover_max is not None and collection == CDSE_S2_COLLECTION:
        query["eo:cloud_cover"] = {"lte": float(cloud_cover_max)}
    if orbit_number is not None:
        query["sat:relative_orbit"] = {"eq": int(orbit_number)}
    if direction is not None:
        query["sat:orbit_state"] = {"eq": str(direction).lower()}
    if timeliness is not None:
        query["product:timeliness"] = {"eq": str(timeliness)}
    if query:
        payload["query"] = query

    post_fn = http_post or requests.post
    headers = {"Content-Type": "application/json"}
    token = None
    try:
        creds = load_cdse_credentials()
        if creds["access_token"]:
            token = creds["access_token"]
    except Exception:
        token = None
    if token:
        headers["Authorization"] = f"Bearer {token}"

    response = post_fn(CDSE_STAC_SEARCH_URL, json=payload, headers=headers, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    features = data.get("features") or []

    scenes = [
        _normalize_cdse_feature(feat, collection=collection, aoi_wgs84=aoi_wgs84)
        for feat in features
        if feat.get("id")
    ]
    return [scene for scene in scenes if scene.get("acquisition_date")]


def search_cdse_s2_scenes(
    *,
    start_date: str,
    end_date: str,
    aoi: BaseGeometry | dict[str, Any],
    aoi_crs: str = "EPSG:4326",
    bands: list[str] | tuple[str, ...] = tuple(S2_BANDS),
    max_results: int = 50,
    cloud_cover_max: float | None = 30.0,
    sort_direction: str = "desc",
    timeliness: str | None = None,
    http_post: Callable[..., Any] | None = None,
) -> list[dict[str, Any]]:
    """Query CDSE Sentinel-2 L2A STAC items containing all requested optical bands."""
    scenes = search_cdse_scenes(
        collection=CDSE_S2_COLLECTION,
        start_date=start_date,
        end_date=end_date,
        aoi=aoi,
        aoi_crs=aoi_crs,
        max_results=max_results,
        cloud_cover_max=cloud_cover_max,
        sort_direction=sort_direction,
        timeliness=timeliness,
        http_post=http_post,
    )
    required = list(bands)
    return [scene for scene in scenes if all(b in scene.get("band_assets", {}) for b in required)]


def search_cdse_s1_scenes(
    *,
    start_date: str,
    end_date: str,
    aoi: BaseGeometry | dict[str, Any],
    aoi_crs: str = "EPSG:4326",
    orbit_number: int | None = None,
    direction: str | None = None,
    max_results: int = 50,
    sort_direction: str = "desc",
    timeliness: str | None = None,
    http_post: Callable[..., Any] | None = None,
) -> list[dict[str, Any]]:
    """Query CDSE Sentinel-1 GRD NRT STAC items matching orbit/timeliness constraints."""
    return search_cdse_scenes(
        collection=CDSE_S1_COLLECTION,
        start_date=start_date,
        end_date=end_date,
        aoi=aoi,
        aoi_crs=aoi_crs,
        max_results=max_results,
        orbit_number=orbit_number,
        direction=direction,
        sort_direction=sort_direction,
        timeliness=timeliness,
        http_post=http_post,
    )


def _download_cdse_asset_geotiff(
    *,
    scene: dict[str, Any],
    bands: list[str] | tuple[str, ...],
    aoi: BaseGeometry | dict[str, Any],
    aoi_crs: str,
    output_path: Path,
    crs: str | None = None,
    resolution: float = 10.0,
) -> Path:
    if rasterio is None:
        raise ImportError("rasterio is required to download and align CDSE raster assets.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        return output_path

    band_assets = scene.get("band_assets") or {}
    missing_bands = [b for b in bands if b not in band_assets]
    if missing_bands:
        raise FileNotFoundError(f"CDSE scene {scene.get('id')} is missing asset hrefs for bands {missing_bands}.")

    aoi_geom = shape(aoi) if isinstance(aoi, dict) else aoi
    with asset_environment(band_assets[bands[0]]["href"]):
        with rasterio.open(band_assets[bands[0]]["href"]) as ref:
            target_crs = CRS.from_user_input(crs) if crs else ref.crs
            geom_proj = aoi_geom
            if CRS.from_user_input(aoi_crs) != target_crs:
                transformer = Transformer.from_crs(aoi_crs, target_crs, always_xy=True)
                geom_proj = transform_geometry(transformer.transform, geom_proj)
            minx, miny, maxx, maxy = geom_proj.bounds
            width = max(1, int(np.ceil((maxx - minx) / resolution)))
            height = max(1, int(np.ceil((maxy - miny) / resolution)))
            dst_transform = rasterio.transform.from_origin(minx, maxy, resolution, resolution)
            stack = np.full((len(bands), height, width), np.nan, dtype=np.float32)

        for idx, band in enumerate(bands):
            href = band_assets[band]["href"]
            with rasterio.open(href) as src:
                dst_band = np.full((height, width), np.nan, dtype=np.float32)
                reproject(
                    source=rasterio.band(src, 1),
                    destination=dst_band,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=dst_transform,
                    dst_crs=target_crs,
                    dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                )
                stack[idx] = dst_band

        with rasterio.open(
            output_path,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=len(bands),
            dtype="float32",
            crs=target_crs,
            transform=dst_transform,
            nodata=np.nan,
            compress="LZW",
        ) as dst:
            dst.write(stack)
            dst.descriptions = tuple(bands)
            tags = {
                "provider": "cdse",
                "scene_id": str(scene.get("id") or ""),
                "scl_asset_href": (scene.get("scl_asset") or {}).get("href", ""),
                "acquisition_date": str(scene.get("acquisition_date") or ""),
                "acquisition_datetime_utc": str(scene.get("acquisition_datetime_utc") or ""),
                "bands": ",".join(bands),
            }
            if scene.get("relative_orbit") is not None:
                tags["relative_orbit"] = str(scene["relative_orbit"])
            if scene.get("orbit_direction"):
                tags["orbit_direction"] = str(scene["orbit_direction"])
            dst.update_tags(**tags)

    return output_path


def download_cdse_s2(
    *,
    out_folder: str | Path,
    scene: dict[str, Any],
    aoi: BaseGeometry | dict[str, Any],
    aoi_crs: str = "EPSG:4326",
    bands: list[str] | tuple[str, ...] = tuple(S2_BANDS),
    crs: str | None = None,
) -> Path:
    """Download a CDSE Sentinel-2 L2A scene cropped to the requested AOI."""
    from hashlib import sha256
    token = sha256(str(scene["id"]).encode()).hexdigest()[:12]
    out_path = Path(out_folder) / f"cdse_s2_{scene['acquisition_date']}_{token}.tif"
    return _download_cdse_asset_geotiff(
        scene=scene,
        bands=bands,
        aoi=aoi,
        aoi_crs=aoi_crs,
        output_path=out_path,
        crs=crs,
        resolution=10.0,
    )


def download_cdse_s1(
    *,
    out_folder: str | Path,
    scene: dict[str, Any],
    aoi: BaseGeometry | dict[str, Any],
    aoi_crs: str = "EPSG:4326",
    bands: list[str] | tuple[str, ...] = tuple(S1_BANDS),
    crs: str | None = None,
) -> Path:
    """Download a CDSE Sentinel-1 GRD NRT scene cropped to the requested AOI."""
    out_path = Path(out_folder) / f"cdse_s1_{scene['acquisition_date']}_{scene['id']}.tif"
    return _download_cdse_asset_geotiff(
        scene=scene,
        bands=bands,
        aoi=aoi,
        aoi_crs=aoi_crs,
        output_path=out_path,
        crs=crs,
        resolution=10.0,
    )
