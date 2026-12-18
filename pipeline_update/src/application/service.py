"""Event assessment service that reuses saved outputs and the official inference runner."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from datetime import datetime, timezone

UTC = timezone.utc
from pathlib import Path
from uuid import uuid4

from src.application.dataset import ROOT, find_patch_inputs, list_events, patches_for_event
from src.application.result_store import OUTPUT_ROOT, find_valid_result

INFERENCE_RUNNER = ROOT / "scripts" / "test_inference.py"
ANALYSIS_LOCK = threading.Lock()


def _acquisition_metadata(row: dict, uid: str, inputs: dict[str, Path]) -> dict:
    """Build provenance for the four local xBD-S12 input rasters."""
    sources = {
        "s1_pre": {
            "acquisition_date": row["s1_date_pre"],
            "scene_id": row["s1_ids_pre"],
            "orbit": row["s1_orbit_pre"],
            "direction": row["s1_direction_pre"],
            "path": str(inputs["s1_pre"].resolve()),
        },
        "s1_post": {
            "acquisition_date": row["s1_date_post"],
            "scene_id": row["s1_ids_post"],
            "orbit": row["s1_orbit_post"],
            "direction": row["s1_direction_post"],
            "path": str(inputs["s1_post"].resolve()),
        },
        "s2_pre": {
            "acquisition_date": row["s2_date_pre"],
            "tile_id": row["s2_mgrs_tile"],
            "cloud_score": float(row["s2_cs_pre"]),
            "path": str(inputs["s2_pre"].resolve()),
        },
        "s2_post": {
            "acquisition_date": row["s2_date_post"],
            "tile_id": row["s2_mgrs_tile"],
            "cloud_score": float(row["s2_cs_post"]),
            "path": str(inputs["s2_post"].resolve()),
        },
    }
    return {
        "dataset": "official processed xBD-S12 archive",
        "metadata_path": str((ROOT / "data" / "xbd_s12" / "xbd_s12_metadata.geojson").resolve()),
        "xbd_uid": uid,
        "disaster": row["disaster"],
        "event_split": row["event_split"],
        "xbd_tier": row["xbd_tier"],
        "sources": sources,
        "preprocessing": {
            "source": "official preprocessed xBD-S12 TIFFs; no radiometric edits or resampling applied",
            "s1_band_order": ["VV", "VH"],
            "s2_band_order": ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"],
            "normalization": "checkpoint 1st/99th percentile statistics, clamped to [0, 1]",
        },
    }


def _new_output_dir(uid: str) -> Path:
    """Allocate a unique folder so assessment never overwrites an earlier run."""
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    parent = OUTPUT_ROOT / "disaster_assessment"
    parent.mkdir(parents=True, exist_ok=True)
    output_dir = parent / f"{uid}_{timestamp}_{uuid4().hex[:6]}"
    output_dir.mkdir()
    return output_dir


def _run_inference(row: dict, uid: str, inputs: dict[str, Path]) -> tuple[dict | None, str | None]:
    """Run the existing validation inference CLI for one complete local input set."""
    output_dir = _new_output_dir(uid)
    provenance_path = output_dir / "acquisition_metadata.json"
    provenance_path.write_text(
        json.dumps(_acquisition_metadata(row, uid, inputs), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    command = [
        sys.executable,
        str(INFERENCE_RUNNER),
        "--s1-pre",
        str(inputs["s1_pre"]),
        "--s1-post",
        str(inputs["s1_post"]),
        "--s2-pre",
        str(inputs["s2_pre"]),
        "--s2-post",
        str(inputs["s2_post"]),
        "--acquisition-metadata",
        str(provenance_path),
        "--output-dir",
        str(output_dir),
    ]
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    try:
        result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
        (output_dir / "execution.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode:
            return None, f"Inference exited with status {result.returncode}; see {output_dir.relative_to(ROOT)}/execution.log."
        saved = find_valid_result(uid)
        if saved is None or Path(saved["output_dir"]) != output_dir.relative_to(ROOT):
            return None, f"Inference completed but output validation failed; inspect {output_dir.relative_to(ROOT)}."
        return saved, None
    except OSError as error:
        (output_dir / "execution.log").write_text(str(error) + "\n", encoding="utf-8")
        return None, f"Could not launch inference: {error}"


def analyze_event(event_id: str) -> dict:
    """Assess one metadata event, reusing outputs and inferring only complete local inputs."""
    with ANALYSIS_LOCK:
        rows = patches_for_event(event_id)
        if not rows:
            raise KeyError(f"Unknown disaster event: {event_id}")

        results = []
        skipped = []
        newly_processed = 0
        for row in rows:
            uid = row["xbd_uid"]
            result = find_valid_result(uid)
            if result is not None:
                result["status"] = "existing"
                results.append(result)
                continue

            inputs = find_patch_inputs(uid)
            missing = [f"{role}: {path.relative_to(ROOT)}" for role, path in inputs.items() if not path.is_file()]
            if missing:
                skipped.append({"uid": uid, "reason": "Missing local satellite input(s): " + ", ".join(missing)})
                continue

            result, error = _run_inference(row, uid, inputs)
            if error:
                skipped.append({"uid": uid, "reason": error})
                continue
            result["status"] = "new"
            newly_processed += 1
            results.append(result)

        totals = {key: sum(item["pixel_counts"][key] for item in results) for key in ("background", "intact", "damaged", "masked")}
        return {
            "event_id": event_id,
            "event_name": next(event["name"] for event in list_events() if event["id"] == event_id),
            "patches_found": len(rows),
            "processed_count": len(results),
            "newly_processed_count": newly_processed,
            "skipped_count": len(skipped),
            "combined_pixel_counts": totals,
            "results": results,
            "skipped": skipped,
            "accuracy_notice": "Predictions are model outputs, not verified accuracy measurements. Pixel totals are not building counts.",
        }