"""Scheduled / continuous near-real-time AOI poller with idempotency and alerting."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any, Callable

import requests

from src.acquisition.catalog import LocalAcquisitionCatalog
from src.application.disaster_pipeline import DisasterPipeline
from src.application.disaster_request import DisasterRequest

UTC = timezone.utc
LOGGER = logging.getLogger(__name__)


@dataclass
class NrtWatchTarget:
    """Configuration for a watched disaster AOI polled on a schedule."""

    aoi_id: str
    aoi: Any
    pre_date_range: tuple[str, str]
    post_date_range: tuple[str, str] | None = None
    location: str | None = None
    disaster_type: str | None = None
    aoi_crs: str = "EPSG:4326"
    sensor_mode: str = "auto_best_available"
    selection_policy: str = "latest_valid"
    max_cloud_cover: float = 30.0
    min_aoi_valid_percent: float | None = 50.0
    max_post_age_hours: float | None = 12.0
    strict_freshness: bool = False
    allow_masked_pixels: bool = False
    model_registry_dir: str | None = None
    s1_provider: str = "auto"
    s2_provider: str = "auto"
    preferred_model: str | None = None
    output_dir: str | None = None
    local_data_dirs: tuple[str, ...] = ()
    relative_orbit: int | None = None
    orbit_direction: str | None = None
    earth_engine_project: str | None = None
    webhook_url: str | None = None
    post_window_lookback_days: int = 7


def _extract_post_scene_provenance(result: dict[str, Any]) -> dict[str, Any]:
    stages = result.get("stages") or {}
    acq_meta = (stages.get("acquisition") or {}).get("metadata") or {}
    prep_meta = (stages.get("preprocessing") or {}).get("metadata") or {}
    inf_meta = (stages.get("inference") or {}).get("metadata") or {}

    decision = acq_meta.get("decision") or {}
    selection = acq_meta.get("selection") or {
        role: state["selection"] for role, state in decision.get("roles", {}).items()
        if state.get("selection")
    }
    freshness = acq_meta.get("freshness") or {}
    post_role = next(
        (r for r in ("s2_post", "s1_post") if r in selection and selection[r].get("scene_id")),
        next(iter(selection.keys()), None),
    )
    post_sel = selection.get(post_role, {}) if post_role else {}
    post_fresh = freshness.get(post_role, post_sel.get("freshness") or {}) if post_role else {}

    scene_id = post_sel.get("scene_id")
    acq_utc = post_sel.get("acquisition_datetime_utc") or post_fresh.get("acquisition_datetime_utc")
    age_hours = post_fresh.get("image_age_hours")
    stale = bool(post_fresh.get("stale_against_max_post_age", False))
    degraded_from = (
        inf_meta.get("degraded_from")
        or prep_meta.get("degraded_from")
        or decision.get("degraded_from")
        or acq_meta.get("degraded_from")
    )
    sensor_mode = (
        inf_meta.get("sensor_mode")
        or prep_meta.get("sensor_mode")
        or decision.get("active_sensor_mode")
        or acq_meta.get("sensor_mode")
    )
    cloud_obscured_percent = inf_meta.get("cloud_obscured_percent")
    if cloud_obscured_percent is None:
        overall_valid = (prep_meta.get("model_input_validation") or {}).get("overall_valid_percent")
        if overall_valid is not None:
            cloud_obscured_percent = round(100.0 - float(overall_valid), 4)

    inf_outputs = (stages.get("inference") or {}).get("output_paths") or []
    return {
        "scene_id": scene_id,
        "post_role": post_role,
        "sensor_mode": sensor_mode,
        "degraded_from": degraded_from,
        "acquisition_datetime_utc": acq_utc,
        "image_age_hours": age_hours,
        "stale_against_max_post_age": stale,
        "cloud_obscured_percent": cloud_obscured_percent,
        "assessment_path": inf_outputs[0] if inf_outputs else None,
    }


def _classify_alert(target: NrtWatchTarget, result: dict[str, Any], prov: dict[str, Any]) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    status = result.get("status", "unknown")
    stages = result.get("stages") or {}
    errors: list[str] = []
    for rec in stages.values():
        errors.extend(rec.get("errors") or [])
    error_text = " ; ".join(str(e) for e in errors)

    if prov.get("degraded_from"):
        alert_type = (
            "DEGRADED_TO_SAR"
            if prov.get("sensor_mode") == "sar_pair"
            else ("DEGRADED_TO_OPTICAL" if prov.get("sensor_mode") == "optical_pair" else "SENSOR_DEGRADED")
        )
        alerts.append(
            {
                "event_type": alert_type,
                "aoi_id": target.aoi_id,
                "scene_id": prov.get("scene_id"),
                "timestamp_utc": now_iso,
                "details": {
                    "degraded_from": prov["degraded_from"],
                    "active_sensor_mode": prov.get("sensor_mode"),
                },
            }
        )

    if prov.get("stale_against_max_post_age"):
        alerts.append(
            {
                "event_type": "STALE_IMAGERY",
                "aoi_id": target.aoi_id,
                "scene_id": prov.get("scene_id"),
                "timestamp_utc": now_iso,
                "details": {
                    "image_age_hours": prov.get("image_age_hours"),
                    "max_post_age_hours": target.max_post_age_hours,
                },
            }
        )

    if status in {"completed", "succeeded"}:
        alerts.append(
            {
                "event_type": "NEW_ASSESSMENT_READY",
                "aoi_id": target.aoi_id,
                "scene_id": prov.get("scene_id"),
                "timestamp_utc": now_iso,
                "details": prov,
            }
        )
    elif "min_aoi_valid_percent" in error_text or "cloud cover" in error_text.lower() or "scl" in error_text.lower():
        alerts.append(
            {
                "event_type": "INSUFFICIENT_DATA_CLOUDY",
                "aoi_id": target.aoi_id,
                "scene_id": prov.get("scene_id"),
                "timestamp_utc": now_iso,
                "details": {"errors": errors},
            }
        )
    elif status == "blocked":
        alerts.append(
            {
                "event_type": "PIPELINE_BLOCKED",
                "aoi_id": target.aoi_id,
                "scene_id": prov.get("scene_id"),
                "timestamp_utc": now_iso,
                "details": {"errors": errors, "sensor_mode": prov.get("sensor_mode")},
            }
        )
    else:
        alerts.append(
            {
                "event_type": "PIPELINE_ERROR",
                "aoi_id": target.aoi_id,
                "scene_id": prov.get("scene_id"),
                "timestamp_utc": now_iso,
                "details": {"status": status, "errors": errors},
            }
        )
    return alerts


class NrtAoiMonitor:
    """Idempotent continuous AOI poller dispatching fresh assessments and alerts."""

    def __init__(
        self,
        catalog_db_path: str | Path,
        *,
        pipeline_runner: Callable[[DisasterRequest], dict[str, Any]] | None = None,
        http_post: Callable[..., Any] | None = None,
    ) -> None:
        self.catalog = LocalAcquisitionCatalog(catalog_db_path)
        self.pipeline_runner = pipeline_runner
        self.http_post = http_post or requests.post

    def build_request(self, target: NrtWatchTarget, *, now_utc: datetime | None = None) -> DisasterRequest:
        now = now_utc or datetime.now(UTC)
        post_range = target.post_date_range
        if post_range is None:
            start_day = (now - timedelta(days=target.post_window_lookback_days)).date().isoformat()
            end_day = now.date().isoformat()
            post_range = (start_day, end_day)

        return DisasterRequest(
            location=target.location or target.aoi_id,
            aoi=target.aoi,
            aoi_crs=target.aoi_crs,
            disaster_type=target.disaster_type,
            pre_date_range=target.pre_date_range,
            post_date_range=post_range,
            sensor_mode=target.sensor_mode,
            selection_policy=target.selection_policy,
            max_cloud_cover=target.max_cloud_cover,
            min_aoi_valid_percent=target.min_aoi_valid_percent,
            max_post_age_hours=target.max_post_age_hours,
            strict_freshness=target.strict_freshness,
            allow_masked_pixels=target.allow_masked_pixels,
            model_registry_dir=target.model_registry_dir,
            s1_provider=target.s1_provider,
            s2_provider=target.s2_provider,
            preferred_model=target.preferred_model,
            output_dir=target.output_dir,
            local_data_dirs=tuple(target.local_data_dirs),
            relative_orbit=target.relative_orbit,
            orbit_direction=target.orbit_direction,
            earth_engine_project=target.earth_engine_project,
        )

    def poll_target(self, target: NrtWatchTarget, *, now_utc: datetime | None = None) -> dict[str, Any]:
        """Run one poll cycle for a target AOI, deduplicating already processed post scenes."""
        request = self.build_request(target, now_utc=now_utc)
        if self.pipeline_runner is not None:
            result = self.pipeline_runner(request)
        else:
            # Each poll owns its manifest and predictions. Prior runs are immutable.
            from uuid import uuid4
            request.output_dir = Path(request.output_dir) / uuid4().hex
            request.event_workspace = request.output_dir / "inputs"
            result = DisasterPipeline(request).run()

        prov = _extract_post_scene_provenance(result)
        scene_id = prov.get("scene_id") or f"run-{result.get('status', 'unknown')}"

        if prov.get("scene_id") and result.get("status") in {"completed", "succeeded"} and self.catalog.has_processed_scene(target.aoi_id, scene_id):
            return {
                "aoi_id": target.aoi_id,
                "scene_id": scene_id,
                "status": "skipped_duplicate",
                "alerts": [],
                "provenance": prov,
            }

        alerts = _classify_alert(target, result, prov)
        primary_alert = alerts[-1]["event_type"] if alerts else None

        if prov.get("scene_id"):
            self.catalog.record_nrt_run(
                aoi_id=target.aoi_id,
                scene_id=scene_id,
                status=result.get("status", "unknown"),
                sensor_mode=prov.get("sensor_mode"),
                degraded_from=prov.get("degraded_from"),
                acquisition_datetime_utc=prov.get("acquisition_datetime_utc"),
                image_age_hours=prov.get("image_age_hours"),
                cloud_obscured_percent=prov.get("cloud_obscured_percent"),
                alert_type=primary_alert,
                assessment_path=prov.get("assessment_path"),
                payload={"alerts": alerts, "provenance": prov},
            )

        webhook_delivered = False
        if target.webhook_url and result.get("status") in {"completed", "succeeded"} and prov.get("assessment_path"):
            payload = {
                "aoi_id": target.aoi_id,
                "tif_path": prov["assessment_path"],
                "provenance": prov,
                "alerts": alerts,
            }
            try:
                resp = self.http_post(target.webhook_url, json=payload, timeout=15.0)
                webhook_delivered = getattr(resp, "status_code", 500) < 400
            except Exception as exc:
                LOGGER.warning("Failed NRT webhook push to %s: %s", target.webhook_url, exc)

        return {
            "aoi_id": target.aoi_id,
            "scene_id": scene_id,
            "status": result.get("status", "unknown"),
            "alerts": alerts,
            "provenance": prov,
            "webhook_delivered": webhook_delivered,
        }

    def run_loop(
        self,
        targets: list[NrtWatchTarget],
        *,
        interval_seconds: float = 600.0,
        max_iterations: int | None = 1,
    ) -> list[list[dict[str, Any]]]:
        """Execute periodic AOI polling cycles up to max_iterations (or forever when None)."""
        history: list[list[dict[str, Any]]] = []
        iteration = 0
        while max_iterations is None or iteration < max_iterations:
            cycle_results = [self.poll_target(target) for target in targets]
            history.append(cycle_results)
            iteration += 1
            if max_iterations is not None and iteration >= max_iterations:
                break
            time.sleep(max(1.0, float(interval_seconds)))
        return history


def load_watch_targets(config_path: str | Path) -> list[NrtWatchTarget]:
    """Load watch targets from JSON configuration."""
    data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    raw_targets = data.get("targets", data) if isinstance(data, dict) else data
    targets: list[NrtWatchTarget] = []
    for item in raw_targets:
        raw = dict(item)
        raw["pre_date_range"] = tuple(raw["pre_date_range"])
        if raw.get("post_date_range") is not None:
            raw["post_date_range"] = tuple(raw["post_date_range"])
        if raw.get("local_data_dirs") is not None:
            raw["local_data_dirs"] = tuple(raw["local_data_dirs"])
        targets.append(NrtWatchTarget(**raw))
    return targets


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Poll NRT disaster AOIs idempotently.")
    parser.add_argument("--config", required=True, help="JSON file listing NrtWatchTarget entries.")
    parser.add_argument("--catalog-db", default="outputs/nrt_monitor_catalog.db", help="SQLite catalog DB path.")
    parser.add_argument("--interval-seconds", type=float, default=600.0, help="Seconds between poll cycles.")
    parser.add_argument("--max-iterations", type=int, default=1, help="Number of cycles (0 = run continuously).")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    targets = load_watch_targets(args.config)
    monitor = NrtAoiMonitor(args.catalog_db)
    max_iters = None if args.max_iterations == 0 else args.max_iterations
    history = monitor.run_loop(
        targets,
        interval_seconds=args.interval_seconds,
        max_iterations=max_iters,
    )
    print(json.dumps(history, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
