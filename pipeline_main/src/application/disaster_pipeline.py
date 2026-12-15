"""Top-level orchestration for disaster-specific acquisition and assessment."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.windows import Window

from src.acquisition.manager import AcquisitionManager
from src.application.disaster_request import DisasterRequest
from src.constants import INFERENCE_PATCH_SIZE
from src.inference.from_file import validate_inference_inputs
from src.preprocessing.pipeline import PreprocessingPipeline

LOGGER = logging.getLogger(__name__)
STAGES = ("discovery", "acquisition", "preprocessing", "inference")


class DisasterPipeline:
    """Coordinate local discovery, acquisition, unified preprocessing and pretrained inference."""

    def __init__(
        self,
        request: DisasterRequest | dict[str, Any],
        *,
        local_roots: list[str | Path] | None = None,
        workspace_root: str | Path | None = None,
        inference_factory: Callable[[], Any] | None = None,
        allow_clear_crop: bool = False,
    ) -> None:
        if isinstance(request, dict):
            request = DisasterRequest(**request)
        self.request = request
        self.local_roots = list(local_roots) if local_roots is not None else list(request.local_data_dirs)
        self.workspace_root = Path(workspace_root) if workspace_root is not None else Path(request.event_workspace)
        self.manager = AcquisitionManager(request=request, local_roots=self.local_roots)
        self.preprocessing = PreprocessingPipeline(request=request, workspace_root=self.workspace_root)
        self.inference_factory = inference_factory
        self.allow_clear_crop = allow_clear_crop

    def run(
        self,
        *,
        acquisition_manifest: str | Path | None = None,
        prepared_output_dir: str | Path | None = None,
        stages: tuple[str, ...] | list[str] | None = None,
    ) -> dict[str, Any]:
        """Run selected stages, defaulting to the complete local-first assessment workflow."""
        self.request.validate()
        selected_stages = tuple(STAGES if stages is None else stages)
        unsupported = set(selected_stages) - set(STAGES)
        if unsupported:
            raise ValueError(f"Unknown pipeline stage(s): {sorted(unsupported)}.")
        if len(set(selected_stages)) != len(selected_stages):
            raise ValueError("Pipeline stages must not be repeated.")
        stage_records: dict[str, dict[str, Any]] = {
            stage: self._stage_record("skipped", reason="stage was not selected", next_stage_can_proceed=False) for stage in STAGES
        }

        manifest_path: Path | None = Path(acquisition_manifest).resolve() if acquisition_manifest is not None else None
        decision: dict[str, Any] | None = None

        if manifest_path is not None:
            if not manifest_path.is_file():
                stage_records["acquisition"] = self._stage_record(
                    "failed", input_paths=[str(manifest_path)], errors=[f"Acquisition manifest does not exist: {manifest_path}"]
                )
                return self._result(stage_records, manifest_path)
            try:
                self.preprocessing._validate_manifest_request(manifest_path)
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest_inputs = manifest.get("inputs", {})
                source_paths = {}
                for role in self.request.required_inputs:
                    record = manifest_inputs.get(role)
                    if not isinstance(record, dict) or not record.get("path"):
                        raise ValueError(f"Acquisition manifest is missing a source path for {role}.")
                    source_path = Path(record["path"])
                    if not source_path.is_absolute():
                        source_path = Path.cwd() / source_path
                    source_path = source_path.resolve()
                    if not source_path.is_file():
                        raise FileNotFoundError(f"Acquisition source file for {role} does not exist: {source_path}")
                    source_paths[role] = source_path
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                stage_records["discovery"] = self._stage_record("skipped", reason="A supplied acquisition manifest bypasses local discovery.")
                stage_records["acquisition"] = self._stage_record(
                    "failed",
                    input_paths=[str(manifest_path)],
                    errors=[f"{type(exc).__name__}: {exc}"],
                    next_stage_can_proceed=False,
                )
                return self._result(stage_records, manifest_path)
            stage_records["discovery"] = self._stage_record(
                "skipped", reason="A verified acquisition manifest was supplied.", next_stage_can_proceed=True
            )
            stage_records["acquisition"] = self._stage_record(
                "reused",
                input_paths=[str(manifest_path), *(str(path) for path in source_paths.values())],
                output_paths=[str(manifest_path)],
                metadata={"source_paths": {role: str(path) for role, path in source_paths.items()}},
                next_stage_can_proceed=True,
            )
        elif "discovery" in selected_stages:
            try:
                discovery = self.manager.discover_local_inputs()
                decision = self.manager.decide_required_inputs(discovery)
                stage_records["discovery"] = self._stage_record(
                    "completed",
                    input_paths=[str(root) for root in self.local_roots],
                    metadata={"decision": decision},
                    next_stage_can_proceed=True,
                )
                LOGGER.info("Local discovery completed: %s", decision)
            except Exception as exc:
                stage_records["discovery"] = self._stage_record("failed", errors=[f"{type(exc).__name__}: {exc}"], next_stage_can_proceed=False)
                LOGGER.exception("Local imagery discovery failed")
                return self._result(stage_records, None)

        if manifest_path is None and "acquisition" in selected_stages:
            if decision is None:
                stage_records["acquisition"] = self._stage_record(
                    "blocked", errors=["Acquisition requires local discovery results."], next_stage_can_proceed=False
                )
                return self._result(stage_records, None)
            try:
                self.manager.fetch_remote_missing(decision)
                manifest_path = self.manager.write_acquisition_manifest(decision)
                stage_records["acquisition"] = self._stage_record(
                    "completed",
                    input_paths=[state["path"] for state in decision["roles"].values() if state.get("status") == "available"],
                    output_paths=[state["path"] for state in decision["roles"].values() if state.get("status") == "downloaded"]
                    + [str(manifest_path)],
                    metadata={"decision": decision},
                    warnings=[
                        f"{role} unavailable locally and acquired remotely"
                        for role in self.request.required_inputs
                        if decision["roles"][role]["status"] == "downloaded"
                    ],
                    next_stage_can_proceed=True,
                )
                LOGGER.info("Acquisition completed; manifest: %s", manifest_path)
            except Exception as exc:
                for role, state in decision["roles"].items():
                    if state.get("status") == "failed":
                        stage_records["acquisition"] = self._stage_record(
                            "failed",
                            metadata={"decision": decision, "failed_role": role},
                            errors=[f"{type(exc).__name__}: {exc}"],
                            next_stage_can_proceed=False,
                        )
                        break
                else:
                    stage_records["acquisition"] = self._stage_record(
                        "failed", metadata={"decision": decision}, errors=[f"{type(exc).__name__}: {exc}"]
                    )
                LOGGER.exception("Satellite acquisition failed")
                return self._result(stage_records, None)

        if "preprocessing" in selected_stages:
            if manifest_path is None:
                stage_records["preprocessing"] = self._stage_record(
                    "blocked", errors=["Preprocessing requires a complete acquisition manifest."], next_stage_can_proceed=False
                )
                return self._result(stage_records, None)
            output_dir = Path(prepared_output_dir) if prepared_output_dir else self.workspace_root / "preprocessed"
            if not output_dir.is_absolute():
                output_dir = Path.cwd() / output_dir
            try:
                self.preprocessing._validate_manifest_request(manifest_path)
                prepared, reused = self._prepare_or_reuse(manifest_path, output_dir)
                source_inputs = json.loads(manifest_path.read_text(encoding="utf-8")).get("inputs", {})
                prepared_input_paths = [str(manifest_path)]
                for role in self.request.required_inputs:
                    value = source_inputs[role]["path"]
                    source_path = Path(value)
                    if not source_path.is_absolute():
                        source_path = Path.cwd() / source_path
                    prepared_input_paths.append(str(source_path.resolve()))
                prepared_output_paths = []
                for record in prepared.get("outputs", {}).values():
                    for field in ("path", "valid_mask_path", "scl_path"):
                        value = record.get(field)
                        if value:
                            prepared_output_paths.append(str(self._resolve_prepared_path(value, output_dir)))
                metadata_path = output_dir / "preprocessing_manifest.json"
                if metadata_path.is_file():
                    prepared_output_paths.append(str(metadata_path.resolve()))
                stage_records["preprocessing"] = self._stage_record(
                    "reused" if reused else "completed",
                    input_paths=prepared_input_paths,
                    output_paths=prepared_output_paths,
                    metadata={
                        "model_input_validation": prepared.get("model_input_validation"),
                        "area": prepared.get("area"),
                        "outputs": prepared.get("outputs"),
                        "source_inputs": source_inputs,
                    },
                    next_stage_can_proceed=True,
                )
                LOGGER.info("Unified preprocessing %s: %s", "reused" if reused else "completed", output_dir)
            except Exception as exc:
                stage_records["preprocessing"] = self._stage_record(
                    "failed",
                    input_paths=[str(manifest_path)],
                    output_paths=[str(output_dir)],
                    errors=[f"{type(exc).__name__}: {exc}"],
                )
                LOGGER.exception("Unified preprocessing failed")
                return self._result(stage_records, manifest_path)
        else:
            prepared = None

        if "inference" in selected_stages:
            if prepared is None:
                stage_records["inference"] = self._stage_record("blocked", errors=["Inference requires completed or reused preprocessing outputs."])
                return self._result(stage_records, manifest_path)
            compatible, reason, input_paths = self._check_model_compatibility(prepared, output_dir)
            cropped = False
            if not compatible and self.allow_clear_crop and reason and "invalid pixels on the model grid" in reason:
                try:
                    clear_inputs = self._clear_crop(input_paths, self.workspace_root)
                    if clear_inputs is not None:
                        validate_inference_inputs(clear_inputs)
                        input_paths = clear_inputs
                        compatible = cropped = True
                except (ValueError, OSError) as error:
                    LOGGER.warning("Clear-area crop could not be used: %s", error)
            if not compatible:
                stage_records["inference"] = self._stage_record(
                    "blocked",
                    input_paths=[str(path) for path in input_paths.values()],
                    metadata={"model": self.request.preferred_model or "xbd-s12", "inference_executed": False},
                    errors=[reason],
                    next_stage_can_proceed=False,
                )
                LOGGER.warning("Inference blocked by model-input compatibility: %s", reason)
                return self._result(stage_records, manifest_path)

            prediction_path = self._prediction_path()
            if prediction_path.exists():
                stage_records["inference"] = self._stage_record(
                    "blocked",
                    input_paths=[str(path) for path in input_paths.values()],
                    output_paths=[str(prediction_path)],
                    errors=["Refusing to overwrite an existing inference output."],
                )
                return self._result(stage_records, manifest_path)
            try:
                inference = self._make_inference()
                inference.run_inference(
                    fp_s1_pre=input_paths["s1_pre"],
                    fp_s1_post=input_paths["s1_post"],
                    fp_s2_pre=input_paths["s2_pre"],
                    fp_s2_post=input_paths["s2_post"],
                    output_fp=prediction_path,
                )
                if not prediction_path.is_file():
                    raise RuntimeError("Inference returned without creating the requested prediction GeoTIFF.")
                with rasterio.open(prediction_path) as prediction, rasterio.open(input_paths["s2_pre"]) as reference:
                    if (
                        prediction.shape != reference.shape
                        or prediction.crs != reference.crs
                        or tuple(prediction.transform) != tuple(reference.transform)
                    ):
                        raise ValueError("Prediction raster grid does not match the prepared reference raster.")
                stage_records["inference"] = self._stage_record(
                    "completed",
                    input_paths=[str(path) for path in input_paths.values()],
                    output_paths=[str(prediction_path.resolve())],
                    metadata={"inference_executed": True, "model": self.request.preferred_model or "xbd-s12", "clear_area_crop": cropped},
                    next_stage_can_proceed=True,
                )
                LOGGER.info("Pretrained inference completed: %s", prediction_path)
            except Exception as exc:
                stage_records["inference"] = self._stage_record(
                    "failed",
                    input_paths=[str(path) for path in input_paths.values()],
                    output_paths=[str(prediction_path)],
                    metadata={"inference_executed": True},
                    errors=[f"{type(exc).__name__}: {exc}"],
                )
                LOGGER.exception("Pretrained inference execution failed")
                return self._result(stage_records, manifest_path)

        return self._result(stage_records, manifest_path)

    def _prepare_or_reuse(self, manifest_path: Path, output_dir: Path) -> tuple[dict[str, Any], bool]:
        metadata_path = output_dir / "preprocessing_manifest.json"
        if not metadata_path.is_file():
            return self.preprocessing.prepare_from_manifest(manifest_path, output_dir), False
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        recorded_manifest = metadata.get("source_manifest")
        if not recorded_manifest or Path(recorded_manifest).resolve() != manifest_path.resolve():
            raise ValueError(f"Existing preprocessing is not derived from this acquisition manifest: {metadata_path}")
        source_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        source_inputs = source_manifest.get("inputs", {})
        outputs = metadata.get("outputs")
        if not isinstance(outputs, dict) or set(outputs) != set(self.request.required_inputs):
            raise ValueError(f"Existing preprocessing metadata is incomplete: {metadata_path}")
        for role, record in outputs.items():
            source = source_inputs.get(role, {})
            if record.get("scene_ids") != source.get("scene_ids") or record.get("acquisition_date") != source.get("acquisition_date"):
                raise ValueError(f"Existing prepared {role} provenance does not match the acquisition manifest.")
            raster_path = self._resolve_prepared_path(record.get("path"), output_dir)
            mask_path = self._resolve_prepared_path(record.get("valid_mask_path"), output_dir)
            if not raster_path.is_file() or not mask_path.is_file():
                raise FileNotFoundError(f"Existing prepared {role} raster or validity mask is missing.")
        return metadata, True

    @staticmethod
    def _resolve_prepared_path(value: str | None, output_dir: Path) -> Path:
        if not value:
            raise ValueError("Prepared-output metadata is missing a raster path.")
        path = Path(value)
        if path.is_absolute():
            return path
        project_path = Path.cwd() / path
        return project_path if project_path.is_file() else output_dir / path

    def _check_model_compatibility(self, prepared: dict[str, Any], output_dir: Path) -> tuple[bool, str | None, dict[str, Path]]:
        requested_model = self.request.preferred_model
        if requested_model not in (None, "xbd-s12", "prs-eth/xbd-s12"):
            return False, f"Preferred model {requested_model!r} is not supported by the existing InferenceFromHub interface.", {}
        output_records = prepared.get("outputs", {})
        input_paths = {
            role: self._resolve_prepared_path(output_records.get(role, {}).get("path"), output_dir) for role in self.request.required_inputs
        }
        if set(input_paths) != set(("s1_pre", "s1_post", "s2_pre", "s2_post")):
            return False, "The xBD-S12 inference contract requires all four Sentinel inputs.", input_paths
        try:
            validate_inference_inputs(input_paths)
        except (FileNotFoundError, ValueError) as exc:
            recorded_errors = prepared.get("model_input_validation", {}).get("errors", [])
            if recorded_errors:
                details = "; ".join(recorded_errors)
                return False, details, input_paths
            return False, str(exc), input_paths
        model_validation = prepared.get("model_input_validation", {})
        if not model_validation.get("inference_compatible", False):
            details = model_validation.get("errors") or [
                model_validation.get("inference_block_reason") or "preprocessing marked the inputs incompatible"
            ]
            return False, "; ".join(details), input_paths
        return True, None, input_paths

    def _clear_crop(self, paths: dict[str, Path], output_dir: Path) -> dict[str, Path] | None:
        """Save the largest square of shared, valid pixels without filling any gaps."""
        common = None
        reference = None
        for path in paths.values():
            with rasterio.open(path) as src:
                grid = (src.shape, src.transform, src.crs)
                if reference is not None and grid != reference:
                    return None
                reference = grid
                valid = np.all(src.read_masks() > 0, axis=0) & np.all(np.isfinite(src.read()), axis=0)
                common = valid if common is None else common & valid

        sums = np.pad(common.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)

        def valid_windows(size: int):
            return sums[size:, size:] - sums[:-size, size:] - sums[size:, :-size] + sums[:-size, :-size] == size * size

        low, high = INFERENCE_PATCH_SIZE, min(common.shape)
        if low > high or not valid_windows(low).any():
            return None
        while low < high:
            middle = (low + high + 1) // 2
            if valid_windows(middle).any():
                low = middle
            else:
                high = middle - 1
        candidates = valid_windows(low)
        row, column = np.unravel_index(candidates.argmax(), candidates.shape)
        window = Window(int(column), int(row), low, low)
        destination = output_dir / "clear_area"
        destination.mkdir(parents=True, exist_ok=True)
        cropped = {}
        for role, path in paths.items():
            with rasterio.open(path) as src:
                target = destination / path.name
                profile = src.profile.copy()
                profile.update(width=low, height=low, transform=src.window_transform(window))
                with rasterio.open(target, "w", **profile) as dst:
                    dst.write(src.read(window=window))
                    dst.descriptions = src.descriptions
                    dst.update_tags(**src.tags())
                cropped[role] = target
        LOGGER.info("Using a %sx%s clear area for inference.", low, low)
        return cropped

    def _make_inference(self) -> Any:
        if self.inference_factory is not None:
            return self.inference_factory()
        from src.inference.from_hub import InferenceFromHub

        return InferenceFromHub()

    def _prediction_path(self) -> Path:
        output_dir = Path(self.request.output_dir) / "assessment"
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir / "damage_map.tif"

    @staticmethod
    def _stage_record(
        status: str,
        *,
        input_paths: list[str] | None = None,
        output_paths: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        errors: list[str] | None = None,
        warnings: list[str] | None = None,
        reason: str | None = None,
        next_stage_can_proceed: bool = False,
        executed: bool | None = None,
        reused: bool | None = None,
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "status": status,
            "input_paths": input_paths or [],
            "output_paths": output_paths or [],
            "metadata": metadata or {},
            "errors": errors or [],
            "warnings": warnings or [],
            "next_stage_can_proceed": next_stage_can_proceed,
            "executed": status in ("completed", "failed") if executed is None else executed,
            "reused": status == "reused" if reused is None else reused,
        }
        if reason:
            record["reason"] = reason
        return record

    def _result(self, stages: dict[str, dict[str, Any]], manifest_path: Path | None) -> dict[str, Any]:
        statuses = [record["status"] for record in stages.values()]
        if "failed" in statuses:
            status = "failed"
        elif "blocked" in statuses:
            status = "blocked"
        elif stages["inference"]["status"] == "completed":
            status = "succeeded"
        else:
            status = "partial"
        result = {
            "status": status,
            "request": self.request.to_dict(),
            "workflow": "disaster-assessment",
            "acquisition_manifest": str(manifest_path) if manifest_path else None,
            "stages": stages,
            "inference_executed": stages["inference"]["status"] == "completed",
            "prediction_paths": stages["inference"]["output_paths"] if stages["inference"]["status"] == "completed" else [],
            "created_at": datetime.now().astimezone().isoformat(),
        }
        try:
            self.workspace_root.mkdir(parents=True, exist_ok=True)
            summary_path = self.workspace_root / "assessment_run.json"
            timestamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")
            suffix = 0
            serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
            while True:
                candidate_path = summary_path if suffix == 0 else self.workspace_root / f"assessment_run_{timestamp}_{suffix}.json"
                try:
                    with candidate_path.open("x", encoding="utf-8") as output:
                        output.write(serialized)
                    summary_path = candidate_path
                    break
                except FileExistsError:
                    suffix += 1
            result["assessment_metadata_path"] = str(summary_path.resolve())
        except OSError as exc:
            LOGGER.error("Unable to persist assessment summary: %s", exc)
            result["persistence_error"] = f"{type(exc).__name__}: {exc}"
        LOGGER.info("Disaster assessment pipeline finished with status=%s", result["status"])
        return result


def run_disaster_pipeline(
    request: DisasterRequest | dict[str, Any],
    *,
    local_roots: list[str | Path] | None = None,
    workspace_root: str | Path | None = None,
    acquisition_manifest: str | Path | None = None,
    prepared_output_dir: str | Path | None = None,
    stages: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Convenience wrapper for the complete disaster assessment workflow."""
    return DisasterPipeline(request=request, local_roots=local_roots, workspace_root=workspace_root).run(
        acquisition_manifest=acquisition_manifest,
        prepared_output_dir=prepared_output_dir,
        stages=stages,
    )
