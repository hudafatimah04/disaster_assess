"""Benchmarking, xView2/xBD-S12 validation gating, and manifest packaging for unimodal models.

Supports:
1. Evaluating aligned localization/damage prediction rasters or arrays against ground-truth
   xBD-S12 masks and computing xView2-style F1_loc, F1_dmg, and F1_final = 0.3*F1_loc + 0.7*F1_dmg.
2. Enforcing validation gates before marking a unimodal S1-only or S2-only model as validated.
3. Packaging local PyTorch checkpoints + normalization metadata into a versioned registry
   directory with `model_manifest.json` consumable by `src/inference/registry.py`.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

UTC = timezone.utc

try:
    import rasterio
except ImportError:  # pragma: no cover - optional in lightweight test environments
    rasterio = None

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None


DEFAULT_THRESHOLDS: dict[str, float] = {
    "min_f1_loc": 0.55,
    "min_f1_dmg": 0.35,
    "min_f1_final": 0.42,
}

SENSOR_MODE_ROLES: dict[str, tuple[str, ...]] = {
    "paired": ("s1_pre", "s1_post", "s2_pre", "s2_post"),
    "optical_pair": ("s2_pre", "s2_post"),
    "sar_pair": ("s1_pre", "s1_post"),
}

SENSOR_MODE_STACKED_CHANNELS: dict[str, int] = {
    "paired": 28,
    "optical_pair": 24,
    "sar_pair": 4,
}


@dataclass(frozen=True)
class UnimodalBenchmarkResult:
    """Computed segmentation metrics across evaluated xBD-S12 samples."""

    num_samples: int
    evaluated_pixels: int
    ignored_masked_pixels: int
    f1_loc: float
    f1_dmg: float
    f1_final: float
    per_class_f1: dict[str, float]
    per_class_iou: dict[str, float]
    thresholds: dict[str, float]
    validation_passed: bool


def _safe_f1_iou(tp: int, fp: int, fn: int) -> tuple[float, float]:
    denom_f1 = 2 * tp + fp + fn
    denom_iou = tp + fp + fn
    f1 = (2.0 * tp / denom_f1) if denom_f1 > 0 else 0.0
    iou = (float(tp) / denom_iou) if denom_iou > 0 else 0.0
    return f1, iou


def evaluate_confusion_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    *,
    ignore_index: int = 99,
    thresholds: dict[str, float] | None = None,
    num_samples: int = 1,
) -> UnimodalBenchmarkResult:
    """Compute xBD-S12 localization + damage F1/IoU metrics on class-label arrays.

    Expected labels follow `src/constants.py`:
    - `0`: Background
    - `1`: Intact building
    - `2`: Damaged building
    - `99` (or `ignore_index`): Masked / nodata (excluded from scoring, except when
      predicting 99 on a valid building pixel which counts as a false negative).
    """
    truth_arr = np.asarray(truth, dtype=np.int64)
    pred_arr = np.asarray(prediction, dtype=np.int64)
    if truth_arr.shape != pred_arr.shape:
        raise ValueError(
            f"Ground truth shape {truth_arr.shape} does not match prediction shape {pred_arr.shape}."
        )

    applied_thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    valid_gt_mask = truth_arr != ignore_index
    ignored_count = int((~valid_gt_mask).sum())
    evaluated_count = int(valid_gt_mask.sum())

    t_valid = truth_arr[valid_gt_mask]
    p_valid = pred_arr[valid_gt_mask]

    # Localization: building ({1, 2}) vs non-building ({0, 99})
    gt_building = (t_valid == 1) | (t_valid == 2)
    pred_building = (p_valid == 1) | (p_valid == 2)
    loc_tp = int(np.logical_and(gt_building, pred_building).sum())
    loc_fp = int(np.logical_and(~gt_building, pred_building).sum())
    loc_fn = int(np.logical_and(gt_building, ~pred_building).sum())
    f1_loc, loc_iou = _safe_f1_iou(loc_tp, loc_fp, loc_fn)

    per_class_f1: dict[str, float] = {}
    per_class_iou: dict[str, float] = {"building_loc": round(loc_iou, 6)}
    class_names = {0: "background", 1: "intact", 2: "damaged"}
    for cls_id, cls_name in class_names.items():
        gt_c = t_valid == cls_id
        pred_c = p_valid == cls_id
        tp = int(np.logical_and(gt_c, pred_c).sum())
        fp = int(np.logical_and(~gt_c, pred_c).sum())
        fn = int(np.logical_and(gt_c, ~pred_c).sum())
        cls_f1, cls_iou = _safe_f1_iou(tp, fp, fn)
        per_class_f1[cls_name] = round(cls_f1, 6)
        per_class_iou[cls_name] = round(cls_iou, 6)

    # Damage harmonic/mean F1 across building damage classes (1: intact, 2: damaged)
    dmg_classes = [per_class_f1["intact"], per_class_f1["damaged"]]
    if all(score > 0.0 for score in dmg_classes):
        f1_dmg = float(2.0 / sum(1.0 / s for s in dmg_classes))
    else:
        f1_dmg = float(sum(dmg_classes) / len(dmg_classes))

    f1_final = 0.3 * f1_loc + 0.7 * f1_dmg
    passed = (
        evaluated_count > 0
        and f1_loc >= applied_thresholds["min_f1_loc"]
        and f1_dmg >= applied_thresholds["min_f1_dmg"]
        and f1_final >= applied_thresholds["min_f1_final"]
    )

    return UnimodalBenchmarkResult(
        num_samples=int(num_samples),
        evaluated_pixels=evaluated_count,
        ignored_masked_pixels=ignored_count,
        f1_loc=round(f1_loc, 6),
        f1_dmg=round(f1_dmg, 6),
        f1_final=round(f1_final, 6),
        per_class_f1=per_class_f1,
        per_class_iou=per_class_iou,
        thresholds={k: float(v) for k, v in applied_thresholds.items()},
        validation_passed=bool(passed),
    )


def _load_mask_array(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path)
    if suffix == ".npz":
        data = np.load(path)
        key = "mask" if "mask" in data else list(data.keys())[0]
        return data[key]
    if suffix in {".tif", ".tiff"} and rasterio is not None:
        with rasterio.open(path) as src:
            return src.read(1)
    if Image is not None:
        with Image.open(path) as img:
            return np.asarray(img)
    raise RuntimeError(f"Unable to read mask file '{path}' (missing rasterio/PIL).")


def evaluate_prediction_directories(
    truth_dir: str | Path,
    prediction_dir: str | Path,
    *,
    ignore_index: int = 99,
    thresholds: dict[str, float] | None = None,
) -> UnimodalBenchmarkResult:
    """Evaluate all matching mask files across truth_dir and prediction_dir."""
    t_dir = Path(truth_dir)
    p_dir = Path(prediction_dir)
    if not t_dir.exists():
        raise FileNotFoundError(f"Truth directory does not exist: {t_dir}")
    if not p_dir.exists():
        raise FileNotFoundError(f"Prediction directory does not exist: {p_dir}")

    supported = {".npy", ".npz", ".tif", ".tiff", ".png"}
    truth_files = {
        p.stem: p for p in sorted(t_dir.iterdir()) if p.is_file() and p.suffix.lower() in supported
    }
    pred_files = {
        p.stem: p for p in sorted(p_dir.iterdir()) if p.is_file() and p.suffix.lower() in supported
    }
    common_stems = sorted(set(truth_files) & set(pred_files))
    if not common_stems:
        raise ValueError(f"No matching sample stems found between '{t_dir}' and '{p_dir}'.")

    truth_list = [_load_mask_array(truth_files[stem]).ravel() for stem in common_stems]
    pred_list = [_load_mask_array(pred_files[stem]).ravel() for stem in common_stems]
    return evaluate_confusion_metrics(
        np.concatenate(truth_list),
        np.concatenate(pred_list),
        ignore_index=ignore_index,
        thresholds=thresholds,
        num_samples=len(common_stems),
    )


def build_validated_model_manifest(
    *,
    model_id: str,
    sensor_mode: str,
    architecture: str,
    loc_checkpoints: list[str],
    dmg_checkpoints: list[str],
    benchmark_result: UnimodalBenchmarkResult,
    normalization_stats: dict[str, Any] | None = None,
    supports_validity_masks: bool = True,
    aliases: list[str] | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Construct a schema-validated `model_manifest.json` dictionary."""
    if sensor_mode not in SENSOR_MODE_ROLES:
        raise ValueError(f"Unsupported sensor_mode '{sensor_mode}'.")
    if architecture not in {"unet", "siamese"}:
        raise ValueError(f"Unsupported architecture '{architecture}'.")
    if not loc_checkpoints or not dmg_checkpoints:
        raise ValueError("Both loc_checkpoints and dmg_checkpoints must be non-empty.")

    stacked_channels = SENSOR_MODE_STACKED_CHANNELS[sensor_mode]
    expected_model_channels = stacked_channels if architecture == "unet" else stacked_channels // 2
    manifest = {
        "schema_version": 1,
        "model_id": model_id,
        "aliases": list(aliases or []),
        "sensor_mode": sensor_mode,
        "required_roles": list(SENSOR_MODE_ROLES[sensor_mode]),
        "requires_pre_post_pair": True,
        "supports_validity_masks": bool(supports_validity_masks),
        "architecture": architecture,
        "stacked_channels": stacked_channels,
        "model_in_channels": expected_model_channels,
        "loc_checkpoints": [str(x) for x in loc_checkpoints],
        "dmg_checkpoints": [str(x) for x in dmg_checkpoints],
        "normalization_stats": normalization_stats or {},
        "held_out_metrics": asdict(benchmark_result),
        "thresholds": dict(benchmark_result.thresholds),
        "validation_passed": bool(benchmark_result.validation_passed),
        "validated_on_xbd_s12": bool(benchmark_result.validation_passed),
        "created_at_utc": datetime.now(UTC).isoformat(),
        "notes": notes
        or (
            "Validated on xBD-S12 held-out benchmark."
            if benchmark_result.validation_passed
            else "Failed xBD-S12 validation gate; inference must remain blocked."
        ),
    }
    return manifest


def write_model_manifest(manifest: dict[str, Any], output_dir: str | Path) -> Path:
    """Write `model_manifest.json` into output_dir and return the written file path."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "model_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def package_validated_checkpoints(
    *,
    output_dir: str | Path,
    model_id: str,
    sensor_mode: str,
    architecture: str,
    loc_checkpoint_paths: list[str | Path],
    dmg_checkpoint_paths: list[str | Path],
    benchmark_result: UnimodalBenchmarkResult,
    normalization_stats: dict[str, Any] | None = None,
    supports_validity_masks: bool = True,
    aliases: list[str] | None = None,
    require_validation_pass: bool = True,
) -> Path:
    """Validate checkpoint dimensions, export HuggingFace-style folders, and write manifest."""
    if require_validation_pass and not benchmark_result.validation_passed:
        raise ValueError(
            f"Validation gate failed for '{model_id}' "
            f"(F1_loc={benchmark_result.f1_loc}, F1_dmg={benchmark_result.f1_dmg}, "
            f"F1_final={benchmark_result.f1_final}). Refusing to package as validated."
        )

    import torch
    from src.models.siamese import SiameseUnetLateFusion
    from src.models.unet import UNetWithInputSkip

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stacked_channels = SENSOR_MODE_STACKED_CHANNELS[sensor_mode]
    expected_in_channels = stacked_channels if architecture == "unet" else stacked_channels // 2
    model_cls = UNetWithInputSkip if architecture == "unet" else SiameseUnetLateFusion

    exported_loc: list[str] = []
    exported_dmg: list[str] = []
    for prefix, paths, target_list in [
        ("loc", loc_checkpoint_paths, exported_loc),
        ("dmg", dmg_checkpoint_paths, exported_dmg),
    ]:
        for idx, ckpt in enumerate(paths):
            ckpt_path = Path(ckpt)
            if ckpt_path.is_dir():
                model = model_cls.from_pretrained(ckpt_path)
            else:
                state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                if isinstance(state, dict):
                    state_dict = state.get("model") or state.get("state_dict") or state
                else:
                    state_dict = state
                cfg = state.get("config", {}) if isinstance(state, dict) else {}
                encoder_name = cfg.get("encoder_name", "resnet34")
                in_ch = int(cfg.get("in_channels", expected_in_channels))
                num_classes = int(cfg.get("out_channels", cfg.get("num_classes", 1 if prefix == "loc" else 3)))
                if in_ch != expected_in_channels:
                    raise ValueError(
                        f"Checkpoint '{ckpt_path}' has in_channels={in_ch}, "
                        f"expected {expected_in_channels} for {sensor_mode}/{architecture}."
                    )
                model = model_cls(
                    encoder_name=encoder_name,
                    encoder_weights=None,
                    in_channels=in_ch,
                    out_channels=num_classes,
                    normalization_stats=normalization_stats,
                )
                model.load_state_dict(state_dict, strict=False)

            dest = out_dir / f"{prefix}_{idx}"
            model.save_pretrained(dest)
            target_list.append(str(dest.resolve()))

    if normalization_stats:
        (out_dir / "normalization.json").write_text(
            json.dumps(normalization_stats, indent=2),
            encoding="utf-8",
        )

    manifest = build_validated_model_manifest(
        model_id=model_id,
        sensor_mode=sensor_mode,
        architecture=architecture,
        loc_checkpoints=exported_loc,
        dmg_checkpoints=exported_dmg,
        benchmark_result=benchmark_result,
        normalization_stats=normalization_stats,
        supports_validity_masks=supports_validity_masks,
        aliases=aliases,
    )
    return write_model_manifest(manifest, out_dir)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate and package unimodal disaster models.")
    parser.add_argument("--truth-dir", required=True, help="Directory with ground-truth masks.")
    parser.add_argument("--pred-dir", required=True, help="Directory with predicted class masks.")
    parser.add_argument("--model-id", required=True, help="Target registry model ID (e.g. xbd-s12-s2).")
    parser.add_argument(
        "--sensor-mode",
        required=True,
        choices=sorted(SENSOR_MODE_ROLES.keys()),
        help="Sensor mode represented by this model.",
    )
    parser.add_argument(
        "--architecture",
        default="unet",
        choices=("unet", "siamese"),
        help="Model architecture (stacked unet or late-fusion siamese).",
    )
    parser.add_argument("--loc-checkpoint", action="append", default=[], help="Localization checkpoint path/dir.")
    parser.add_argument("--dmg-checkpoint", action="append", default=[], help="Damage checkpoint path/dir.")
    parser.add_argument("--output-dir", required=True, help="Directory to write model_manifest.json.")
    parser.add_argument("--normalization-json", help="Optional normalization stats JSON file.")
    parser.add_argument("--min-f1-loc", type=float, default=DEFAULT_THRESHOLDS["min_f1_loc"])
    parser.add_argument("--min-f1-dmg", type=float, default=DEFAULT_THRESHOLDS["min_f1_dmg"])
    parser.add_argument("--min-f1-final", type=float, default=DEFAULT_THRESHOLDS["min_f1_final"])
    parser.add_argument("--package-checkpoints", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    thresholds = {
        "min_f1_loc": args.min_f1_loc,
        "min_f1_dmg": args.min_f1_dmg,
        "min_f1_final": args.min_f1_final,
    }
    norm_stats = None
    if args.normalization_json:
        norm_stats = json.loads(Path(args.normalization_json).read_text(encoding="utf-8"))

    result = evaluate_prediction_directories(
        args.truth_dir,
        args.pred_dir,
        thresholds=thresholds,
    )
    if args.package_checkpoints:
        manifest_path = package_validated_checkpoints(
            output_dir=args.output_dir,
            model_id=args.model_id,
            sensor_mode=args.sensor_mode,
            architecture=args.architecture,
            loc_checkpoint_paths=args.loc_checkpoint,
            dmg_checkpoint_paths=args.dmg_checkpoint,
            benchmark_result=result,
            normalization_stats=norm_stats,
        )
    else:
        manifest = build_validated_model_manifest(
            model_id=args.model_id,
            sensor_mode=args.sensor_mode,
            architecture=args.architecture,
            loc_checkpoints=args.loc_checkpoint or ["unassigned"],
            dmg_checkpoints=args.dmg_checkpoint or ["unassigned"],
            benchmark_result=result,
            normalization_stats=norm_stats,
        )
        manifest_path = write_model_manifest(manifest, args.output_dir)

    print(
        json.dumps(
            {
                "manifest_path": str(manifest_path),
                "validation_passed": result.validation_passed,
                "f1_loc": result.f1_loc,
                "f1_dmg": result.f1_dmg,
                "f1_final": result.f1_final,
            },
            indent=2,
        )
    )
    return 0 if result.validation_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
