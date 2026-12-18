#!/usr/bin/env python3
"""Run official xBD-S12 inference for already staged held-out patch inputs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METADATA_PATH = ROOT / "data" / "xbd_s12" / "xbd_s12_metadata.geojson"
STAGING_ROOT = ROOT / "data" / "xbd_s12_validation"
OUTPUT_ROOT = ROOT / "outputs" / "xbd_s12_validation"
INFERENCE_RUNNER = ROOT / "scripts" / "test_inference.py"
RUN_OUTPUTS = (
    "damage_map.tif",
    "damage_map.png",
    "localization_probability.tif",
    "localization_mask.tif",
    "localization_mask.png",
    "run_summary.json",
    "README.md",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uids", nargs="+", required=True, help="One or more staged xBD-S12 patch UIDs.")
    return parser.parse_args()


def _read_metadata() -> dict[str, dict]:
    data = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return {feature["properties"]["xbd_uid"]: feature["properties"] for feature in data["features"]}


def _acquisition_metadata(uid: str, row: dict) -> dict:
    patch_root = STAGING_ROOT / uid
    sources = {
        "s1_pre": {
            "acquisition_date": row["s1_date_pre"],
            "scene_id": row["s1_ids_pre"],
            "orbit": row["s1_orbit_pre"],
            "direction": row["s1_direction_pre"],
            "path": str((patch_root / "s1" / f"{uid}_pre_disaster_s1.tif").resolve()),
        },
        "s1_post": {
            "acquisition_date": row["s1_date_post"],
            "scene_id": row["s1_ids_post"],
            "orbit": row["s1_orbit_post"],
            "direction": row["s1_direction_post"],
            "path": str((patch_root / "s1" / f"{uid}_post_disaster_s1.tif").resolve()),
        },
        "s2_pre": {
            "acquisition_date": row["s2_date_pre"],
            "tile_id": row["s2_mgrs_tile"],
            "cloud_score": float(row["s2_cs_pre"]),
            "path": str((patch_root / "s2" / f"{uid}_pre_disaster_s2.tif").resolve()),
        },
        "s2_post": {
            "acquisition_date": row["s2_date_post"],
            "tile_id": row["s2_mgrs_tile"],
            "cloud_score": float(row["s2_cs_post"]),
            "path": str((patch_root / "s2" / f"{uid}_post_disaster_s2.tif").resolve()),
        },
    }
    return {
        "dataset": "official processed xBD-S12 archive",
        "metadata_path": str(METADATA_PATH.resolve()),
        "xbd_uid": uid,
        "disaster": row["disaster"],
        "event_split": row["event_split"],
        "xbd_tier": row["xbd_tier"],
        "building_counts": {
            key: int(row[key] or 0)
            for key in ("N_total", "N_intact", "N_minor", "N_major", "N_destroyed", "N_unclassified")
        },
        "source_nodata_percent": {
            "pre": float(row["xbd_perc_nan_pre"] or 0) * 100,
            "post": float(row["xbd_perc_nan_post"] or 0) * 100,
        },
        "sources": sources,
        "preprocessing": {
            "source": "official preprocessed xBD-S12 TIFFs; no radiometric edits or resampling applied",
            "s1_band_order": ["VV", "VH"],
            "s2_band_order": ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"],
            "normalization": "checkpoint 1st/99th percentile statistics, clamped to [0, 1]",
        },
    }


def _run_uid(uid: str, row: dict) -> None:
    if row["event_split"] != "test":
        raise ValueError(f"{uid} is in event split {row['event_split']!r}, not the held-out test split.")
    patch_root = STAGING_ROOT / uid
    output_dir = OUTPUT_ROOT / uid
    expected_metadata = _acquisition_metadata(uid, row)
    if output_dir.exists():
        existing_outputs = [output_dir / name for name in RUN_OUTPUTS if (output_dir / name).exists()]
        if len(existing_outputs) == len(RUN_OUTPUTS):
            print(f"Skipping {uid}: complete outputs already exist.")
            return
        if existing_outputs:
            raise FileExistsError(
                f"Refusing to overwrite existing inference result(s): {', '.join(map(str, existing_outputs))}"
            )
        acquisition_path = output_dir / "acquisition_metadata.json"
        if acquisition_path.exists():
            saved_metadata = json.loads(acquisition_path.read_text(encoding="utf-8"))
            if saved_metadata != expected_metadata:
                raise ValueError(f"Existing acquisition metadata does not match official metadata: {acquisition_path}")
        else:
            acquisition_path.write_text(
                json.dumps(expected_metadata, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        previous_log = output_dir / "execution.log"
        if previous_log.exists():
            attempt = 1
            while (output_dir / f"execution_attempt_{attempt}.log").exists():
                attempt += 1
            previous_log.rename(output_dir / f"execution_attempt_{attempt}.log")
    else:
        output_dir.mkdir(parents=True)
    acquisition_path = output_dir / "acquisition_metadata.json"
    if not acquisition_path.exists():
        acquisition_path.write_text(
            json.dumps(expected_metadata, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    paths = {
        "s1-pre": patch_root / "s1" / f"{uid}_pre_disaster_s1.tif",
        "s1-post": patch_root / "s1" / f"{uid}_post_disaster_s1.tif",
        "s2-pre": patch_root / "s2" / f"{uid}_pre_disaster_s2.tif",
        "s2-post": patch_root / "s2" / f"{uid}_post_disaster_s2.tif",
    }
    missing = [path for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{uid} is not fully staged; missing input(s): " + ", ".join(map(str, missing)))

    command = [
        sys.executable,
        str(INFERENCE_RUNNER),
        "--s1-pre",
        str(paths["s1-pre"]),
        "--s1-post",
        str(paths["s1-post"]),
        "--s2-pre",
        str(paths["s2-pre"]),
        "--s2-post",
        str(paths["s2-post"]),
        "--acquisition-metadata",
        str(acquisition_path),
        "--output-dir",
        str(output_dir),
    ]
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    log = output_dir / "execution.log"
    log.write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"Inference failed for {uid} (exit {result.returncode}); see {log}.")
    print(result.stdout, end="")
    print(f"Execution log: {log.resolve()}")


def main() -> int:
    args = parse_args()
    metadata = _read_metadata()
    if len(set(args.uids)) != len(args.uids):
        raise ValueError("UIDs must be unique.")
    for uid in args.uids:
        if uid not in metadata:
            raise KeyError(f"UID not found in official xBD-S12 metadata: {uid}")
        _run_uid(uid, metadata[uid])
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, FileNotFoundError, KeyError, OSError, ValueError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error
