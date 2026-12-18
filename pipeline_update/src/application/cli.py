"""Command-line entry point for configured disaster assessments."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from src.application.disaster_pipeline import DisasterPipeline
from src.application.disaster_request import DisasterRequest

_REQUEST_FIELDS = {
    "location",
    "event_name",
    "disaster_type",
    "pre_date_range",
    "post_date_range",
    "aoi",
    "aoi_crs",
    "relative_orbit",
    "orbit_direction",
    "local_data_dirs",
    "preferred_model",
    "output_dir",
    "required_inputs",
    "max_cloud_cover",
    "earth_engine_project",
    "sensor_mode",
    "selection_policy",
    "event_time_utc",
    "max_post_age_hours",
    "strict_freshness",
    "min_aoi_valid_percent",
    "allow_masked_pixels",
    "force_full_predictions",
    "model_registry_dir",
    "s1_provider",
    "s2_provider",
    "allow_unvalidated_sar_placeholder",
}


def load_disaster_request(config_path: str | Path) -> DisasterRequest:
    """Load and validate a disaster request from a JSON configuration file."""
    path = Path(config_path)
    try:
        contents = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Unable to read configuration file {path}: {exc}") from exc
    try:
        configuration = json.loads(contents)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path} at line {exc.lineno}, column {exc.colno}: {exc.msg}") from exc
    if not isinstance(configuration, dict):
        raise ValueError("Configuration root must be a JSON object.")

    unknown_fields = sorted(set(configuration) - _REQUEST_FIELDS)
    if unknown_fields:
        raise ValueError(f"Unknown configuration field(s): {unknown_fields}.")

    location = configuration.get("location")
    event_name = configuration.get("event_name")
    if location is not None and not isinstance(location, str):
        raise ValueError("'location' must be a string when supplied.")
    if event_name is not None and not isinstance(event_name, str):
        raise ValueError("'event_name' must be a string when supplied.")
    if location and event_name and location.strip() != event_name.strip():
        raise ValueError("Use either 'location' or 'event_name', or provide the same value for both.")
    configuration["location"] = location or event_name
    configuration.pop("event_name", None)

    if configuration.get("location") is not None and not configuration["location"].strip():
        raise ValueError("'location' or 'event_name' cannot be blank.")
    if configuration.get("aoi") is None and configuration.get("location") is None:
        raise ValueError("Provide at least one of 'event_name', 'location', or 'aoi'.")

    for field in ("pre_date_range", "post_date_range"):
        value = configuration.get(field)
        if not isinstance(value, list) or len(value) != 2 or not all(isinstance(item, str) for item in value):
            raise ValueError(f"'{field}' must be a JSON array with exactly two ISO dates: [start, end].")
        configuration[field] = tuple(value)

    for field in (
        "aoi_crs",
        "disaster_type",
        "preferred_model",
        "output_dir",
        "earth_engine_project",
        "orbit_direction",
        "sensor_mode",
        "selection_policy",
        "event_time_utc",
        "model_registry_dir",
        "s1_provider",
        "s2_provider",
    ):
        value = configuration.get(field)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"'{field}' must be a string when supplied.")

    for field in ("max_post_age_hours", "min_aoi_valid_percent"):
        value = configuration.get(field)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise ValueError(f"'{field}' must be a number when supplied.")

    for bool_field in ("strict_freshness", "allow_masked_pixels", "force_full_predictions", "allow_unvalidated_sar_placeholder"):
        bool_val = configuration.get(bool_field)
        if bool_val is not None and not isinstance(bool_val, bool):
            raise ValueError(f"'{bool_field}' must be a boolean when supplied.")

    local_data_dirs = configuration.get("local_data_dirs", [])
    if not isinstance(local_data_dirs, list) or not all(isinstance(item, str) and item for item in local_data_dirs):
        raise ValueError("'local_data_dirs' must be an array of non-empty directory path strings.")
    configuration["local_data_dirs"] = tuple(local_data_dirs)

    required_inputs = configuration.get("required_inputs")
    if required_inputs is not None:
        if not isinstance(required_inputs, list) or not all(isinstance(item, str) for item in required_inputs):
            raise ValueError("'required_inputs' must be an array of input-role strings.")
        configuration["required_inputs"] = tuple(required_inputs)

    relative_orbit = configuration.get("relative_orbit")
    if relative_orbit is not None and (isinstance(relative_orbit, bool) or not isinstance(relative_orbit, int)):
        raise ValueError("'relative_orbit' must be an integer when supplied.")

    max_cloud_cover = configuration.get("max_cloud_cover")
    if max_cloud_cover is not None and (isinstance(max_cloud_cover, bool) or not isinstance(max_cloud_cover, (int, float))):
        raise ValueError("'max_cloud_cover' must be a number when supplied.")

    try:
        request = DisasterRequest(**configuration)
        request.validate()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid disaster request: {exc}") from exc
    return request


def _dry_run_result(
    pipeline: DisasterPipeline,
    acquisition_manifest: str | Path | None,
    prepared_output_dir: str | Path | None,
) -> dict[str, Any]:
    """Preview stage routing without executing stages or writing outputs."""
    manifest_path = Path(acquisition_manifest).resolve() if acquisition_manifest is not None else None
    stages: dict[str, dict[str, Any]] = {
        stage: {"status": "not_run", "reason": "dry-run; no pipeline stages were executed"} for stage in ("discovery", "acquisition")
    }

    if manifest_path is not None:
        if not manifest_path.is_file():
            raise ValueError(f"Acquisition manifest does not exist: {manifest_path}")
        pipeline.preprocessing._validate_manifest_request(manifest_path)
        stages["discovery"] = {"status": "skipped", "reason": "A verified acquisition manifest was supplied."}
        stages["acquisition"] = {
            "status": "reused",
            "input_paths": [str(manifest_path)],
            "reason": "Manifest dates, AOI, and requested orbit metadata match the request.",
        }
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for role, record in manifest["inputs"].items():
            source_path = Path(record["path"])
            if not source_path.is_absolute():
                source_path = Path.cwd() / source_path
            if not source_path.is_file():
                raise ValueError(f"Manifest source file for {role} does not exist: {source_path}")
        stages["acquisition"]["output_paths"] = [str(manifest_path)]
        stages["acquisition"]["metadata"] = {
            "source_paths": {
                role: str((Path(record["path"]) if Path(record["path"]).is_absolute() else Path.cwd() / record["path"]).resolve())
                for role, record in manifest["inputs"].items()
            }
        }
        preprocessing_status = {
            "status": "not_run",
            "reason": "Manifest accepted; raster processing and full source validation were not run in dry-run mode.",
            "planned_output_dir": str(
                Path(prepared_output_dir).resolve() if prepared_output_dir else (pipeline.workspace_root / "preprocessed").resolve()
            ),
        }
    else:
        stages["discovery"] = {"status": "not_run", "planned_action": "search configured local input directories"}
        stages["acquisition"] = {"status": "not_run", "planned_action": "acquire only missing or unsuitable roles"}
        preprocessing_status = {"status": "not_run", "planned_action": "run manifest-driven unified preprocessing"}

    stages["preprocessing"] = preprocessing_status
    stages["inference"] = {
        "status": "not_run",
        "planned_action": "validate model compatibility, then invoke existing inference if safe",
        "inference_executed": False,
    }
    return {
        "status": "dry_run",
        "request": pipeline.request.to_dict(),
        "acquisition_manifest": str(manifest_path) if manifest_path else None,
        "stages": stages,
        "inference_executed": False,
        "outputs_written": False,
    }


def main(argv: list[str] | None = None) -> int:
    """Run the existing disaster pipeline from a JSON configuration file."""
    parser = argparse.ArgumentParser(description="Run a configured xBD-S12 disaster assessment.")
    parser.add_argument("--config", required=True, help="Path to a JSON disaster request configuration.")
    parser.add_argument("--acquisition-manifest", help="Reuse a verified acquisition manifest instead of discovering/acquiring inputs.")
    parser.add_argument("--prepared-output-dir", help="Override the prepared-data output directory.")
    parser.add_argument("--dry-run", action="store_true", help="Validate the request and preview stages without executing or writing outputs.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        request = load_disaster_request(args.config)
        pipeline = DisasterPipeline(request)
        if args.dry_run:
            result = _dry_run_result(pipeline, args.acquisition_manifest, args.prepared_output_dir)
            print(json.dumps(result, indent=2, allow_nan=False))
            return 0
        result = pipeline.run(
            acquisition_manifest=args.acquisition_manifest,
            prepared_output_dir=args.prepared_output_dir,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(json.dumps(result, indent=2, allow_nan=False))
    if result["status"] == "failed":
        return 1
    if result["status"] == "blocked":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
