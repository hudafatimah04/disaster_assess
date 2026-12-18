#!/usr/bin/env python3
"""Evaluate aligned xBD-S12 predictions against genuine rasterized xBD masks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREDICTION_ROOT = ROOT / "outputs" / "xbd_s12_validation"
DEFAULT_GROUND_TRUTH_ROOT = ROOT / "data" / "xbd_s12_validation"

# xBD mask IDs 2, 3, and 4 (minor, major, destroyed) map to xBD-S12 Damaged.
# IDs 5 (unclassified), 6 (no-data), and 99 (ignore) are excluded.
GROUND_TRUTH_TO_SIMPLIFIED = {0: 0, 1: 1, 2: 2, 3: 2, 4: 2}
PREDICTION_CLASSES = (0, 1, 2)
IGNORED_GROUND_TRUTH_IDS = (5, 6, 99)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate xBD-S12 localization and damage predictions against aligned original xBD masks."
    )
    parser.add_argument("--uids", nargs="+", required=True, help="One or more xBD patch UIDs.")
    parser.add_argument(
        "--prediction-root",
        type=Path,
        default=DEFAULT_PREDICTION_ROOT,
        help="Root containing <UID>/damage_map.tif and localization_mask.tif.",
    )
    parser.add_argument(
        "--ground-truth-root",
        type=Path,
        default=DEFAULT_GROUND_TRUTH_ROOT,
        help="Root containing <UID>/ground_truth_mask_128.tif aligned to the prediction grid.",
    )
    parser.add_argument(
        "--ground-truth-name",
        default="ground_truth_mask_128.tif",
        help="Aligned single-band ground-truth filename inside each UID directory.",
    )
    parser.add_argument("--output", type=Path, help="Optional JSON destination; must not already exist.")
    return parser.parse_args()


def _validate_grid(reference: rasterio.DatasetReader, other: rasterio.DatasetReader, description: str) -> None:
    if other.count != 1:
        raise ValueError(f"{description} must have one band; found {other.count}.")
    if (other.width, other.height) != (reference.width, reference.height):
        raise ValueError(
            f"{description} dimensions {other.width}x{other.height} do not match "
            f"the prediction grid {reference.width}x{reference.height}."
        )
    if other.crs != reference.crs:
        raise ValueError(f"{description} CRS {other.crs} does not match prediction CRS {reference.crs}.")
    if not np.allclose(tuple(other.transform), tuple(reference.transform), rtol=0.0, atol=1e-8):
        raise ValueError(f"{description} affine transform does not match the prediction grid.")


def _class_metrics(confusion: np.ndarray) -> dict[str, dict[str, float | int]]:
    metrics: dict[str, dict[str, float | int]] = {}
    for class_id, name in enumerate(("Background", "Intact", "Damaged")):
        true_positive = int(confusion[class_id, class_id])
        support = int(confusion[class_id].sum())
        predicted = int(confusion[:, class_id].sum())
        metrics[str(class_id)] = {
            "name": name,
            "support": support,
            "predicted_pixels": predicted,
            "precision": true_positive / predicted if predicted else 0.0,
            "recall": true_positive / support if support else 0.0,
            "f1": 2 * true_positive / (support + predicted) if support + predicted else 0.0,
        }
    return metrics


def _confusion_matrix(truth: np.ndarray, prediction: np.ndarray, valid: np.ndarray) -> np.ndarray:
    encoded = truth[valid].astype(np.int64) * len(PREDICTION_CLASSES) + prediction[valid].astype(np.int64)
    return np.bincount(encoded, minlength=9).reshape(3, 3)


def _evaluate_uid(uid: str, prediction_root: Path, ground_truth_root: Path, ground_truth_name: str) -> dict:
    uid_prediction_dir = prediction_root / uid
    damage_path = uid_prediction_dir / "damage_map.tif"
    localization_path = uid_prediction_dir / "localization_mask.tif"
    ground_truth_path = ground_truth_root / uid / ground_truth_name
    missing = [path for path in (damage_path, localization_path, ground_truth_path) if not path.is_file()]
    if missing:
        formatted = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(f"Required prediction or aligned ground-truth file(s) are missing for {uid}:\n{formatted}")

    with rasterio.open(damage_path) as damage_ds, rasterio.open(localization_path) as localization_ds:
        _validate_grid(damage_ds, localization_ds, "Localization prediction")
        with rasterio.open(ground_truth_path) as truth_ds:
            _validate_grid(damage_ds, truth_ds, "Ground-truth mask")
            damage_prediction = damage_ds.read(1)
            localization_prediction = localization_ds.read(1)
            original_truth = truth_ds.read(1)

    invalid_prediction = set(np.unique(damage_prediction).tolist()) - {0, 1, 2, 99}
    if invalid_prediction:
        raise ValueError(f"{uid} damage prediction contains unsupported class IDs: {sorted(invalid_prediction)}")
    invalid_localization = set(np.unique(localization_prediction).tolist()) - {0, 1, 99}
    if invalid_localization:
        raise ValueError(f"{uid} localization mask contains unsupported class IDs: {sorted(invalid_localization)}")
    accepted_truth = set(GROUND_TRUTH_TO_SIMPLIFIED) | set(IGNORED_GROUND_TRUTH_IDS)
    invalid_truth = set(np.unique(original_truth).tolist()) - accepted_truth
    if invalid_truth:
        raise ValueError(f"{uid} ground-truth mask contains unsupported class IDs: {sorted(invalid_truth)}")

    simplified_truth = np.full(original_truth.shape, 99, dtype=np.uint8)
    for original_id, simplified_id in GROUND_TRUTH_TO_SIMPLIFIED.items():
        simplified_truth[original_truth == original_id] = simplified_id

    valid_localization = np.isin(original_truth, tuple(GROUND_TRUTH_TO_SIMPLIFIED)) & (localization_prediction != 99)
    true_buildings = simplified_truth[valid_localization] != 0
    predicted_buildings = localization_prediction[valid_localization] == 1
    true_positive = int(np.count_nonzero(true_buildings & predicted_buildings))
    false_positive = int(np.count_nonzero(~true_buildings & predicted_buildings))
    false_negative = int(np.count_nonzero(true_buildings & ~predicted_buildings))
    localization_precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    localization_recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    localization_f1 = (
        2 * true_positive / (2 * true_positive + false_positive + false_negative)
        if 2 * true_positive + false_positive + false_negative
        else 0.0
    )
    localization_iou = (
        true_positive / (true_positive + false_positive + false_negative)
        if true_positive + false_positive + false_negative
        else 0.0
    )

    valid_damage = np.isin(original_truth, tuple(GROUND_TRUTH_TO_SIMPLIFIED)) & (damage_prediction != 99)
    confusion = _confusion_matrix(simplified_truth, damage_prediction, valid_damage)
    per_class = _class_metrics(confusion)
    support_total = int(confusion.sum())
    class_f1 = [per_class[str(class_id)]["f1"] for class_id in PREDICTION_CLASSES]
    class_supports = [per_class[str(class_id)]["support"] for class_id in PREDICTION_CLASSES]
    return {
        "uid": uid,
        "ground_truth_path": str(ground_truth_path.resolve()),
        "ground_truth_mapping": {
            "0": "Background",
            "1": "Intact",
            "2/3/4": "Damaged (minor/major/destroyed)",
            "5/6/99": "Ignored",
        },
        "localization": {
            "valid_pixels": int(valid_localization.sum()),
            "precision": localization_precision,
            "recall": localization_recall,
            "f1": localization_f1,
            "iou": localization_iou,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
        },
        "damage": {
            "valid_pixels": support_total,
            "class_order": ["Background", "Intact", "Damaged"],
            "confusion_matrix_true_rows_predicted_columns": confusion.tolist(),
            "per_class": per_class,
            "overall_accuracy": float(np.trace(confusion) / support_total) if support_total else 0.0,
            "macro_f1": float(np.mean(class_f1)),
            "weighted_f1": (
                float(np.average(class_f1, weights=class_supports)) if support_total else 0.0
            ),
        },
    }


def main() -> int:
    args = parse_args()
    if len(set(args.uids)) != len(args.uids):
        raise ValueError("UIDs must be unique.")
    results = [
        _evaluate_uid(uid, args.prediction_root, args.ground_truth_root, args.ground_truth_name)
        for uid in args.uids
    ]
    report = {
        "metrics_measured": True,
        "prediction_root": str(args.prediction_root.resolve()),
        "ground_truth_root": str(args.ground_truth_root.resolve()),
        "results": results,
    }
    serialized = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        if args.output.exists():
            raise FileExistsError(f"Refusing to overwrite evaluation output: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
        print(f"Evaluation metrics saved to {args.output.resolve()}")
    else:
        print(serialized)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, OSError, ValueError, rasterio.errors.RasterioError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error
