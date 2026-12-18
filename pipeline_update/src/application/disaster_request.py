"""Request and validation helpers for disaster-scoped satellite analysis."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone

UTC = timezone.utc
from pathlib import Path
from typing import Any

from pyproj import CRS, Transformer
from pyproj.exceptions import CRSError
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as transform_geometry

from src.utils.geometry import get_best_utm_crs


SUPPORTED_SENSOR_MODES = ("paired", "optical_pair", "sar_pair", "auto_best_available")
SUPPORTED_SELECTION_POLICIES = ("midpoint", "latest_valid", "clearest_then_latest", "clearest_then_midpoint")
SUPPORTED_S1_PROVIDERS = ("gee", "cdse", "auto")
SUPPORTED_S2_PROVIDERS = ("earth-search", "cdse", "auto")
SENSOR_MODE_INPUTS = {
    "paired": ("s1_pre", "s1_post", "s2_pre", "s2_post"),
    "auto_best_available": ("s1_pre", "s1_post", "s2_pre", "s2_post"),
    "optical_pair": ("s2_pre", "s2_post"),
    "sar_pair": ("s1_pre", "s1_post"),
}


def _coerce_utc_datetime(value: str | datetime | date | None, field_name: str) -> str | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        parsed = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        return parsed.astimezone(UTC).isoformat().replace("+00:00", "Z")
    if isinstance(value, date):
        return f"{value.isoformat()}T00:00:00Z"
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be an ISO-8601 date or UTC datetime string.") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _coerce_date(value: str | date | None, field_name: str) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError as exc:  # pragma: no cover - validated elsewhere
        raise ValueError(f"{field_name} must be an ISO date string like YYYY-MM-DD.") from exc


def _coerce_geometry(aoi: Any) -> BaseGeometry | None:
    if aoi is None:
        return None
    if hasattr(aoi, "geom_type"):
        return aoi
    if isinstance(aoi, dict):
        if "geometry" in aoi:
            return _coerce_geometry(aoi["geometry"])
        if "coordinates" in aoi:
            from shapely.geometry import shape

            return shape(aoi)
        if "bbox" in aoi:
            bbox = aoi["bbox"]
            return box(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    if isinstance(aoi, (list, tuple)):
        if len(aoi) == 4:
            return box(float(aoi[0]), float(aoi[1]), float(aoi[2]), float(aoi[3]))
        if len(aoi) >= 2 and isinstance(aoi[0], (int, float)) and isinstance(aoi[1], (int, float)):
            from shapely.geometry import Point

            return Point(float(aoi[0]), float(aoi[1]))
    if isinstance(aoi, str):
        try:
            payload = json.loads(aoi)
            return _coerce_geometry(payload)
        except json.JSONDecodeError as exc:
            raise ValueError("AOI string must contain valid GeoJSON or a JSON bbox.") from exc
    raise ValueError(f"Unsupported AOI value: {type(aoi).__name__}.")


@dataclass
class DisasterRequest:
    """Structured description of a disaster investigation."""

    location: str | None
    pre_date_range: tuple[str | date, str | date]
    post_date_range: tuple[str | date, str | date]
    disaster_type: str | None = None
    aoi: BaseGeometry | dict | tuple | list | str | None = None
    aoi_crs: str = "EPSG:4326"
    preferred_model: str | None = None
    output_dir: str | Path | None = None
    required_inputs: tuple[str, ...] | None = None
    local_data_dirs: tuple[str | Path, ...] = ()
    relative_orbit: int | None = None
    orbit_direction: str | None = None
    max_cloud_cover: float = 30.0
    earth_engine_project: str | None = None
    sensor_mode: str = "paired"
    selection_policy: str = "clearest_then_midpoint"
    event_time_utc: str | datetime | date | None = None
    max_post_age_hours: float | None = None
    strict_freshness: bool = False
    min_aoi_valid_percent: float | None = None
    allow_masked_pixels: bool = False
    force_full_predictions: bool = True
    model_registry_dir: str | Path | None = None
    s1_provider: str = "gee"
    s2_provider: str = "earth-search"
    allow_unvalidated_sar_placeholder: bool = False
    event_workspace: Path | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.location is not None and not str(self.location).strip():
            raise ValueError("location cannot be blank when supplied.")
        self.pre_start = _coerce_date(self.pre_date_range[0], "pre_date_range[0]")
        self.pre_end = _coerce_date(self.pre_date_range[1], "pre_date_range[1]")
        self.post_start = _coerce_date(self.post_date_range[0], "post_date_range[0]")
        self.post_end = _coerce_date(self.post_date_range[1], "post_date_range[1]")
        if self.pre_start is None or self.pre_end is None:
            raise ValueError("pre_date_range must contain start and end dates.")
        if self.post_start is None or self.post_end is None:
            raise ValueError("post_date_range must contain start and end dates.")
        if self.pre_start > self.pre_end:
            raise ValueError("pre-disaster date range must be chronological.")
        if self.post_start > self.post_end:
            raise ValueError("post-disaster date range must be chronological.")
        if self.pre_end > self.post_start:
            raise ValueError("pre-disaster window must end before the post-disaster window starts.")

        self.aoi_geometry = _coerce_geometry(self.aoi)
        if self.aoi_geometry is not None and self.aoi_geometry.is_empty:
            raise ValueError("AOI geometry cannot be empty.")
        try:
            aoi_crs = CRS.from_user_input(self.aoi_crs)
        except CRSError as exc:
            raise ValueError(f"Invalid AOI CRS: {self.aoi_crs!r}") from exc
        self.aoi_crs = aoi_crs.to_string()
        if self.aoi_geometry is not None and not self.aoi_geometry.is_valid:
            raise ValueError("AOI geometry must be valid.")
        if self.aoi_geometry is None and self.location is None:
            raise ValueError("Provide a location and/or AOI geometry.")

        if self.sensor_mode not in SUPPORTED_SENSOR_MODES:
            raise ValueError(f"sensor_mode must be one of {SUPPORTED_SENSOR_MODES}; got {self.sensor_mode!r}.")
        if self.selection_policy not in SUPPORTED_SELECTION_POLICIES:
            raise ValueError(f"selection_policy must be one of {SUPPORTED_SELECTION_POLICIES}; got {self.selection_policy!r}.")

        supported_inputs = {"s1_pre", "s1_post", "s2_pre", "s2_post"}
        if self.required_inputs is None:
            self.required_inputs = SENSOR_MODE_INPUTS[self.sensor_mode]
        else:
            self.required_inputs = tuple(dict.fromkeys(self.required_inputs))
        if not self.required_inputs or set(self.required_inputs) - supported_inputs:
            raise ValueError(f"required_inputs must be selected from {sorted(supported_inputs)}.")
        if self.sensor_mode == "optical_pair" and any(role.startswith("s1") for role in self.required_inputs):
            raise ValueError("sensor_mode='optical_pair' cannot require Sentinel-1 inputs.")
        if self.sensor_mode == "sar_pair" and any(role.startswith("s2") for role in self.required_inputs):
            raise ValueError("sensor_mode='sar_pair' cannot require Sentinel-2 inputs.")
        if self.allow_unvalidated_sar_placeholder and self.sensor_mode == "sar_pair":
            raise ValueError("allow_unvalidated_sar_placeholder cannot be enabled with sensor_mode='sar_pair'.")

        self.event_time_utc = _coerce_utc_datetime(self.event_time_utc, "event_time_utc")
        if self.max_post_age_hours is not None:
            if not math.isfinite(float(self.max_post_age_hours)) or float(self.max_post_age_hours) <= 0:
                raise ValueError("max_post_age_hours must be a positive finite number.")
            self.max_post_age_hours = float(self.max_post_age_hours)
        if self.min_aoi_valid_percent is not None:
            if not 0.0 <= float(self.min_aoi_valid_percent) <= 100.0:
                raise ValueError("min_aoi_valid_percent must be between 0 and 100.")
            self.min_aoi_valid_percent = float(self.min_aoi_valid_percent)
        if self.s1_provider not in SUPPORTED_S1_PROVIDERS:
            raise ValueError(f"s1_provider must be one of {SUPPORTED_S1_PROVIDERS}; got {self.s1_provider!r}.")
        if self.s2_provider not in SUPPORTED_S2_PROVIDERS:
            raise ValueError(f"s2_provider must be one of {SUPPORTED_S2_PROVIDERS}; got {self.s2_provider!r}.")
        if self.model_registry_dir is not None:
            self.model_registry_dir = str(Path(self.model_registry_dir))

        if self.relative_orbit is not None and self.relative_orbit <= 0:
            raise ValueError("relative_orbit must be a positive integer.")
        if self.orbit_direction not in (None, "ASCENDING", "DESCENDING"):
            raise ValueError("orbit_direction must be ASCENDING or DESCENDING.")
        if not 0 <= self.max_cloud_cover <= 100:
            raise ValueError("max_cloud_cover must be between 0 and 100.")

        if self.output_dir is None:
            self.output_dir = Path.cwd() / "outputs" / "disaster_requests"
        self.output_dir = Path(self.output_dir)
        if self.event_workspace is None:
            slug = (self.location or "aoi").strip().lower().replace(" ", "-")
            slug = re.sub(r"[^a-z0-9_-]+", "-", slug).strip("-") or "aoi"
            self.event_workspace = self.output_dir / slug[:48]

        if self.aoi_geometry is not None:
            geographic = self.aoi_geometry
            if aoi_crs.to_epsg() != 4326:
                transformer = Transformer.from_crs(aoi_crs, "EPSG:4326", always_xy=True)
                geographic = transform_geometry(transformer.transform, geographic)
            self.crs = get_best_utm_crs(geographic)
        else:
            self.crs = "EPSG:4326"

    @property
    def pre_window(self) -> tuple[str, str]:
        return self.pre_start.isoformat(), self.pre_end.isoformat()

    @property
    def post_window(self) -> tuple[str, str]:
        return self.post_start.isoformat(), self.post_end.isoformat()

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        if self.aoi_geometry is None:
            return (0.0, 0.0, 0.0, 0.0)
        return tuple(self.aoi_geometry.bounds)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation of the request."""
        payload: dict[str, Any] = {
            "location": self.location,
            "disaster_type": self.disaster_type,
            "preferred_model": self.preferred_model,
            "pre_date_range": [self.pre_start.isoformat(), self.pre_end.isoformat()],
            "post_date_range": [self.post_start.isoformat(), self.post_end.isoformat()],
            "output_dir": str(self.output_dir),
            "event_workspace": str(self.event_workspace),
            "crs": self.crs,
            "aoi_crs": self.aoi_crs,
            "required_inputs": list(self.required_inputs),
            "local_data_dirs": [str(path) for path in self.local_data_dirs],
            "relative_orbit": self.relative_orbit,
            "orbit_direction": self.orbit_direction,
            "max_cloud_cover": self.max_cloud_cover,
            "earth_engine_project": self.earth_engine_project,
            "sensor_mode": self.sensor_mode,
            "selection_policy": self.selection_policy,
            "event_time_utc": self.event_time_utc,
            "max_post_age_hours": self.max_post_age_hours,
            "strict_freshness": self.strict_freshness,
            "min_aoi_valid_percent": self.min_aoi_valid_percent,
            "allow_masked_pixels": self.allow_masked_pixels,
            "force_full_predictions": self.force_full_predictions,
            "model_registry_dir": self.model_registry_dir,
            "s1_provider": self.s1_provider,
            "s2_provider": self.s2_provider,
            "allow_unvalidated_sar_placeholder": self.allow_unvalidated_sar_placeholder,
        }
        if self.aoi_geometry is not None:
            payload["aoi"] = json.loads(json.dumps(self.aoi_geometry.__geo_interface__))
        return payload

    def validate(self) -> None:
        """Raise if the request is malformed."""
        self.__post_init__()


def build_disaster_request(
    location: str,
    pre_date_range: tuple[str | date, str | date],
    post_date_range: tuple[str | date, str | date],
    *,
    disaster_type: str | None = None,
    aoi: BaseGeometry | dict | tuple | list | str | None = None,
    preferred_model: str | None = None,
    output_dir: str | Path | None = None,
    aoi_crs: str = "EPSG:4326",
    required_inputs: tuple[str, ...] | None = None,
    local_data_dirs: tuple[str | Path, ...] = (),
    relative_orbit: int | None = None,
    orbit_direction: str | None = None,
    max_cloud_cover: float = 30.0,
    earth_engine_project: str | None = None,
    sensor_mode: str = "paired",
    selection_policy: str = "clearest_then_midpoint",
    event_time_utc: str | datetime | date | None = None,
    max_post_age_hours: float | None = None,
    strict_freshness: bool = False,
    min_aoi_valid_percent: float | None = None,
    force_full_predictions: bool = True,
) -> DisasterRequest:
    """Create a validated disaster request from raw values."""
    return DisasterRequest(
        location=location,
        pre_date_range=pre_date_range,
        post_date_range=post_date_range,
        disaster_type=disaster_type,
        aoi=aoi,
        aoi_crs=aoi_crs,
        preferred_model=preferred_model,
        output_dir=output_dir,
        required_inputs=required_inputs,
        local_data_dirs=local_data_dirs,
        relative_orbit=relative_orbit,
        orbit_direction=orbit_direction,
        max_cloud_cover=max_cloud_cover,
        earth_engine_project=earth_engine_project,
        sensor_mode=sensor_mode,
        selection_policy=selection_policy,
        event_time_utc=event_time_utc,
        max_post_age_hours=max_post_age_hours,
        strict_freshness=strict_freshness,
        min_aoi_valid_percent=min_aoi_valid_percent,
        force_full_predictions=force_full_predictions,
    )
