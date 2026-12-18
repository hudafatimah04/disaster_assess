#!/usr/bin/env python3
"""Run one bounded xBD-S12 inference test using the official Hugging Face models."""

from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
import time
from functools import reduce
from pathlib import Path

import matplotlib
import numpy as np
import rasterio
from pyproj import CRS

ROOT = Path(__file__).resolve().parents[1]


def _load_project_symbols():
    sys.path.insert(0, str(ROOT))
    from src.constants import CLASSES, COLORS, S1_BANDS, S2_BANDS
    from src.inference.from_hub import DEFAULT_DMG_MODELS, DEFAULT_LOC_MODELS, InferenceFromHub

    return CLASSES, COLORS, S1_BANDS, S2_BANDS, DEFAULT_DMG_MODELS, DEFAULT_LOC_MODELS, InferenceFromHub


CLASSES, COLORS, S1_BANDS, S2_BANDS, DEFAULT_DMG_MODELS, DEFAULT_LOC_MODELS, InferenceFromHub = _load_project_symbols()

PATCH_SIZE = 128
PADDING = 32
MAX_TEST_PIXELS = PATCH_SIZE * PATCH_SIZE
OUTPUT_NAMES = (
    "damage_map.tif",
    "damage_map.png",
    "localization_probability.tif",
    "localization_mask.tif",
    "localization_mask.png",
    "run_summary.json",
    "README.md",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one small xBD-S12 inference using official pretrained models. "
            "Provide pre/post Sentinel-1 (VV,VH) and Sentinel-2 (B1...B12) GeoTIFFs "
            "on the same projected, approximately 4 m grid."
        ),
        epilog=(
            "Required inputs: --s1-pre, --s1-post, --s2-pre, --s2-post. "
            "Each Sentinel-1 file must have two bands (VV,VH), each Sentinel-2 file "
            "must have twelve bands (B1,B2,B3,B4,B5,B6,B7,B8,B8A,B9,B11,B12). "
            "All four rasters must have matching CRS, transform, dimensions, and coverage."
        ),
    )
    parser.add_argument("--s1-pre", type=Path, help="Pre-event Sentinel-1 GeoTIFF (VV,VH).")
    parser.add_argument("--s1-post", type=Path, help="Post-event Sentinel-1 GeoTIFF (VV,VH).")
    parser.add_argument("--s2-pre", type=Path, help="Pre-event Sentinel-2 GeoTIFF (12 bands in xBD-S12 order).")
    parser.add_argument("--s2-post", type=Path, help="Post-event Sentinel-2 GeoTIFF (12 bands in xBD-S12 order).")
    parser.add_argument(
        "--preprocessing-manifest",
        type=Path,
        help="Verified acquisition manifest to preprocess with UnifiedPreprocessingEngine before inference.",
    )
    parser.add_argument(
        "--preprocessed-dir",
        type=Path,
        help="Output directory for manifest-driven preprocessing; an existing matching preparation is reused.",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        help="Optional aligned xBD label GeoTIFF (classes 0-6 or simplified 0-2; 5, 6, and 99 are ignored).",
    )
    parser.add_argument(
        "--acquisition-metadata",
        type=Path,
        help="Optional JSON provenance file describing source scenes, dates, and preprocessing.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "xbd_s12_smoke_test",
        help="Directory for outputs (default: outputs/xbd_s12_smoke_test). Existing output files are not overwritten.",
    )
    return parser.parse_args()


def _manifest_prepared_inputs(manifest_path: Path, output_dir: Path) -> tuple[dict, dict[str, Path], Path]:
    from src.preprocessing import PreprocessingPipeline

    manifest_path = manifest_path.resolve()
    output_dir = output_dir.resolve()
    preprocessing_metadata_path = output_dir / "preprocessing_manifest.json"
    if preprocessing_metadata_path.is_file():
        try:
            preprocessing_metadata = json.loads(preprocessing_metadata_path.read_text(encoding="utf-8"))
            acquisition_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Unable to read existing preprocessing/acquisition metadata: {error}") from error
        recorded_manifest = preprocessing_metadata.get("source_manifest")
        if not recorded_manifest or Path(recorded_manifest).resolve() != manifest_path:
            raise ValueError(f"Existing preprocessing outputs are not recorded as derived from {manifest_path}: {preprocessing_metadata_path}")
        outputs = preprocessing_metadata.get("outputs")
        acquisition_inputs = acquisition_manifest.get("inputs")
        expected_roles = {"s1_pre", "s1_post", "s2_pre", "s2_post"}
        if not isinstance(outputs, dict) or set(outputs) != expected_roles or not isinstance(acquisition_inputs, dict):
            raise ValueError(f"Existing preprocessing metadata is incomplete: {preprocessing_metadata_path}")
        paths: dict[str, Path] = {}
        for role in sorted(expected_roles):
            output_record = outputs[role]
            source_record = acquisition_inputs.get(role, {})
            if output_record.get("scene_ids") != source_record.get("scene_ids"):
                raise ValueError(f"Prepared {role} scene IDs do not match the acquisition manifest.")
            if output_record.get("acquisition_date") != source_record.get("acquisition_date"):
                raise ValueError(f"Prepared {role} acquisition date does not match the acquisition manifest.")
            path = Path(output_record.get("path", ""))
            if not path.is_absolute():
                path = ROOT / path
            if not path.is_file():
                raise FileNotFoundError(f"Prepared {role} raster is missing: {path}")
            paths[role] = path.resolve()
    else:
        preprocessing_metadata = PreprocessingPipeline(workspace_root=output_dir).prepare_from_manifest(
            manifest_path,
            output_dir,
            project_root=ROOT,
        )
        paths = {role: (ROOT / record["path"]).resolve() for role, record in preprocessing_metadata["outputs"].items()}
    return preprocessing_metadata, paths, preprocessing_metadata_path


def _check_aligned_grid(paths: dict[str, Path]) -> tuple[dict[str, dict], tuple[int, int]]:
    metadata: dict[str, dict] = {}
    reference = None

    for role, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{role} input does not exist or is not a file: {path}")

        with rasterio.open(path) as src:
            expected_bands = 2 if role.startswith("s1-") else 12
            expected_names = S1_BANDS if role.startswith("s1-") else S2_BANDS
            if src.count != expected_bands:
                raise ValueError(f"{role} must have {expected_bands} bands in {expected_names} order; found {src.count}: {path}")
            if list(src.descriptions) != expected_names:
                raise ValueError(f"{role} band order must be {expected_names}; found {list(src.descriptions)}: {path}")
            if any(np.dtype(dtype).kind not in "uif" for dtype in src.dtypes):
                raise ValueError(f"{role} bands must contain real numeric values; found dtypes {src.dtypes}.")
            if src.width < PATCH_SIZE or src.height < PATCH_SIZE:
                raise ValueError(f"{role} must be at least {PATCH_SIZE}x{PATCH_SIZE} pixels for the model sampler; found {src.width}x{src.height}")
            if src.width * src.height > MAX_TEST_PIXELS:
                raise ValueError(
                    f"{role} is {src.width}x{src.height}; this smoke-test runner is limited to "
                    f"{MAX_TEST_PIXELS:,} pixels per input to keep inference bounded."
                )
            if src.crs is None:
                raise ValueError(f"{role} has no CRS: {path}")

            projected_crs = CRS.from_user_input(src.crs)
            if not projected_crs.is_projected or not projected_crs.axis_info:
                raise ValueError(f"{role} must use a projected CRS with linear units: {src.crs}")
            unit_to_meters = projected_crs.axis_info[0].unit_conversion_factor
            if unit_to_meters is None or not math.isfinite(unit_to_meters):
                raise ValueError(f"{role} CRS has unknown linear units: {src.crs}")
            resolution_x = abs(src.transform.a) * unit_to_meters
            resolution_y = abs(src.transform.e) * unit_to_meters
            if abs(resolution_x - 4.0) > 0.5 or abs(resolution_y - 4.0) > 0.5:
                raise ValueError(f"{role} resolution must be approximately 4 m; found {resolution_x:.3f}m x {resolution_y:.3f}m.")
            if not np.isclose(src.transform.b, 0.0) or not np.isclose(src.transform.d, 0.0):
                raise ValueError(f"{role} has a rotated grid; xBD-S12 inputs must be aligned north-up rasters.")

            grid = (src.width, src.height, src.crs, src.transform)
            if reference is None:
                reference = grid
            else:
                width, height, crs, transform = reference
                if (src.width, src.height) != (width, height):
                    raise ValueError(f"{role} dimensions {src.width}x{src.height} do not match {width}x{height}.")
                if src.crs != crs:
                    raise ValueError(f"{role} CRS {src.crs} does not match the other inputs ({crs}).")
                if not np.allclose(tuple(src.transform), tuple(transform), rtol=0.0, atol=1e-8):
                    raise ValueError(f"{role} transform does not match the other inputs; rasters must share exact pixel alignment.")

            masks = src.read_masks()
            valid_pixels = np.all(masks > 0, axis=0)
            valid_fraction = float(valid_pixels.mean())
            values = src.read()
            nonfinite_values = int(np.count_nonzero(~np.isfinite(values)))
            if nonfinite_values:
                raise ValueError(f"{role} contains {nonfinite_values:,} NaN or infinite pixel values: {path}")
            if valid_fraction < 1.0:
                raise ValueError(
                    f"{role} contains nodata/masked pixels ({(1.0 - valid_fraction):.2%}). "
                    "The official inference normalizes raster values but does not apply an input nodata mask; "
                    "supply compatible preprocessed rasters with nodata gaps handled."
                )

            metadata[role] = {
                "path": str(path.resolve()),
                "bands": src.count,
                "expected_band_order": expected_names,
                "band_descriptions": list(src.descriptions),
                "width": src.width,
                "height": src.height,
                "crs": src.crs.to_string(),
                "transform": list(src.transform),
                "resolution_meters": [resolution_x, resolution_y],
                "dtype": list(src.dtypes),
                "nodata_values": ["NaN" if value is not None and np.isnan(value) else value for value in src.nodatavals],
                "valid_pixel_fraction": valid_fraction,
                "nonfinite_value_count": nonfinite_values,
            }

    return metadata, (reference[1], reference[0])


def _ground_truth_metrics(path: Path, prediction: np.ndarray, reference_path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Ground-truth file does not exist or is not a file: {path}")

    with rasterio.open(reference_path) as reference, rasterio.open(path) as labels:
        if labels.count != 1:
            raise ValueError(f"Ground-truth raster must have one band; found {labels.count}: {path}")
        if (labels.width, labels.height) != (reference.width, reference.height):
            raise ValueError("Ground-truth dimensions do not match the input/output grid.")
        if labels.crs != reference.crs or not np.allclose(tuple(labels.transform), tuple(reference.transform), rtol=0.0, atol=1e-8):
            raise ValueError("Ground-truth CRS or transform does not match the input/output grid.")
        truth = labels.read(1)

    unique_labels = set(np.unique(truth).tolist())
    allowed_labels = {0, 1, 2, 3, 4, 5, 6, 99}
    if not unique_labels.issubset(allowed_labels):
        raise ValueError(f"Ground truth contains values outside the documented xBD classes: {sorted(unique_labels - allowed_labels)}")

    # xBD original damage levels (minor/major/destroyed) are grouped as Damaged by xBD-S12.
    simplified = truth.astype(np.uint8, copy=True)
    for source_class in (3, 4, 5, 6):
        simplified[truth == source_class] = 2 if source_class in (3, 4) else 99
    valid = (simplified != 99) & (prediction != 99)
    if not np.any(valid):
        return {"measured": False, "reason": "No unmasked pixels overlap between ground truth and prediction."}

    confusion = np.bincount(
        (simplified[valid].astype(np.int64) * 3 + prediction[valid].astype(np.int64)),
        minlength=9,
    ).reshape(3, 3)
    per_class = {}
    f1_values = []
    iou_values = []
    for class_id in range(3):
        tp = int(confusion[class_id, class_id])
        support = int(confusion[class_id, :].sum())
        predicted = int(confusion[:, class_id].sum())
        precision = tp / predicted if predicted else None
        recall = tp / support if support else None
        f1 = (2 * tp / (predicted + support)) if predicted + support else None
        union = support + predicted - tp
        iou = tp / union if union else None
        per_class[str(class_id)] = {
            "name": CLASSES[class_id],
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": iou,
        }
        if support and f1 is not None and iou is not None:
            f1_values.append(f1)
            iou_values.append(iou)

    return {
        "measured": True,
        "ground_truth_path": str(path.resolve()),
        "mapping": "0=Background, 1=Intact, 2/3/4=Damaged, 5/6/99=ignored",
        "valid_pixel_count": int(valid.sum()),
        "accuracy": float(np.trace(confusion) / confusion.sum()),
        "per_class": per_class,
        "macro_f1_present_classes": float(np.mean(f1_values)) if f1_values else None,
        "macro_iou_present_classes": float(np.mean(iou_values)) if iou_values else None,
        "confusion_matrix_true_rows_predicted_columns": confusion.tolist(),
        "imbalance_note": "Interpret class-wise scores with the reported per-class support; background pixels can dominate.",
    }


def _validate_ground_truth_grid(path: Path, reference_path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Ground-truth file does not exist or is not a file: {path}")
    with rasterio.open(reference_path) as reference, rasterio.open(path) as labels:
        if labels.count != 1:
            raise ValueError(f"Ground-truth raster must have one band; found {labels.count}: {path}")
        if (labels.width, labels.height) != (reference.width, reference.height):
            raise ValueError("Ground-truth dimensions do not match the input/output grid.")
        if labels.crs != reference.crs or not np.allclose(tuple(labels.transform), tuple(reference.transform), rtol=0.0, atol=1e-8):
            raise ValueError("Ground-truth CRS or transform does not match the input/output grid.")


def _write_visualization(prediction: np.ndarray, path: Path) -> None:
    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch

    rgb = np.zeros((*prediction.shape, 3), dtype=np.uint8)
    for class_id, color in COLORS.items():
        rgb[prediction == class_id] = tuple(bytes.fromhex(color.lstrip("#")))
    invalid = ~np.isin(prediction, list(CLASSES))
    rgb[invalid] = (255, 0, 255)

    fig, axis = plt.subplots(figsize=(9, 9), constrained_layout=True)
    axis.imshow(rgb, interpolation="nearest")
    axis.set_title("xBD-S12 predicted building damage")
    axis.axis("off")
    legend = [Patch(color=COLORS[class_id], label=name) for class_id, name in CLASSES.items()]
    if np.any(invalid):
        legend.append(Patch(color="#ff00ff", label="Invalid prediction"))
    axis.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _predict_localization_probability(infer, paths: dict[str, Path]) -> np.ndarray:
    import torch
    import torch.utils.data as tdata
    from torchgeo.datasets import stack_samples
    from torchgeo.samplers import GridGeoSampler, PreChippedGeoSampler

    from src.inference.from_file import SingleRasterDataset
    from src.inference.from_hub import NormalizeSentinel
    from src.inference.utils import prepare_output, stitch_prediction_to_output

    datasets = [
        SingleRasterDataset(str(paths["s1-pre"]), all_bands=S1_BANDS, transforms=NormalizeSentinel("s1", infer._stats)),
        SingleRasterDataset(str(paths["s2-pre"]), all_bands=S2_BANDS, transforms=NormalizeSentinel("s2", infer._stats)),
        SingleRasterDataset(str(paths["s1-post"]), all_bands=S1_BANDS, transforms=NormalizeSentinel("s1", infer._stats)),
        SingleRasterDataset(str(paths["s2-post"]), all_bands=S2_BANDS, transforms=NormalizeSentinel("s2", infer._stats)),
    ]
    dataset = reduce(lambda left, right: left & right, datasets)
    with rasterio.open(paths["s2-pre"]) as reference:
        width, height = reference.width, reference.height
        output, (offset_h, offset_v), transform = prepare_output(paths["s2-pre"], bbox=None, verbose=False, n_channels=1, dtype=np.float32)
    if width == PATCH_SIZE and height == PATCH_SIZE:
        sampler = PreChippedGeoSampler(dataset)
    else:
        sampler = GridGeoSampler(dataset, size=PATCH_SIZE, stride=PATCH_SIZE - 2 * PADDING)
    dataloader = tdata.DataLoader(dataset, sampler=sampler, batch_size=4, num_workers=0, collate_fn=stack_samples)

    with torch.no_grad():
        for batch in dataloader:
            image = batch["image"].to(infer.device)
            logits = infer._forward_ensemble(image, infer.model_locs, "loc")
            probabilities = torch.sigmoid(logits).squeeze(1).cpu().numpy()
            output = stitch_prediction_to_output(
                probabilities,
                batch["bounds"],
                output,
                transform,
                patch_size=PATCH_SIZE,
                padding=0 if width == PATCH_SIZE and height == PATCH_SIZE else PADDING,
                offset_h=offset_h,
                offset_v=offset_v,
            )
    probability = np.asarray(output, dtype=np.float32)
    if probability.shape != (height, width) or not np.isfinite(probability).all():
        raise RuntimeError("Localization inference returned an invalid probability map.")
    if probability.min() < 0 or probability.max() > 1:
        raise RuntimeError("Localization probabilities fall outside [0, 1].")
    return probability


def _save_localization_outputs(probability: np.ndarray, reference_path: Path, output_dir: Path) -> dict:
    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    binary = (probability > 0.5).astype(np.uint8)
    probability_path = output_dir / "localization_probability.tif"
    mask_path = output_dir / "localization_mask.tif"
    with rasterio.open(reference_path) as reference:
        profile = reference.profile.copy()
        profile.update(driver="GTiff", count=1, dtype="float32", nodata=np.nan, compress="deflate", predictor=3)
        with rasterio.open(probability_path, "w", **profile) as output:
            output.write(probability, 1)
            output.update_tags(source="official xBD-S12 localization ensemble")
        profile.update(dtype="uint8", nodata=99, predictor=2)
        with rasterio.open(mask_path, "w", **profile) as output:
            output.write(binary, 1)
            output.update_tags(source="official xBD-S12 localization ensemble", threshold="0.5")

    mask_png = output_dir / "localization_mask.png"
    rgb = np.empty((*binary.shape, 3), dtype=np.uint8)
    rgb[binary == 0] = tuple(bytes.fromhex(COLORS[0].lstrip("#")))
    rgb[binary == 1] = tuple(bytes.fromhex(COLORS[1].lstrip("#")))
    fig, axis = plt.subplots(figsize=(7, 7), constrained_layout=True)
    axis.imshow(rgb, interpolation="nearest")
    axis.set_title("xBD-S12 localization mask (threshold 0.5)")
    axis.axis("off")
    fig.savefig(mask_png, dpi=140, bbox_inches="tight")
    plt.close(fig)

    return {
        "probability_map": str(probability_path.resolve()),
        "binary_mask": str(mask_path.resolve()),
        "mask_png": str(mask_png.resolve()),
        "threshold": 0.5,
        "building_pixels": int(binary.sum()),
        "building_percent": float(100 * binary.mean()),
        "maximum_probability": float(probability.max()),
        "mean_probability": float(probability.mean()),
        "all_background": bool(binary.sum() == 0),
    }


def _write_readme(path: Path, command: str, inputs: dict[str, dict], summary: dict) -> None:
    input_lines = "\n".join(f"- **{role}:** `{item['path']}`" for role, item in inputs.items())
    provenance = summary.get("source_provenance")
    if provenance:
        source_lines = "\n".join(
            f"- **{role}:** {source['acquisition_date']} — "
            f"{'MGRS tile ' if source.get('tile_id') else ''}"
            f"`{source.get('scene_id') or source.get('product_id') or source.get('tile_id')}`"
            for role, source in provenance["sources"].items()
        )
        provenance_text = (
            f"## Source acquisitions\n\n{source_lines}\n\nFull acquisition and preprocessing metadata: `{summary['source_provenance_path']}`.\n\n"
        )
    else:
        provenance_text = ""
    patch_metadata = ""
    if provenance and {
        "building_counts",
        "disaster",
        "event_split",
        "xbd_tier",
        "xbd_uid",
    }.issubset(provenance):
        counts = provenance["building_counts"]
        patch_metadata = (
            "## Selected patch\n\n"
            f"- **Event / split / tier:** {provenance['disaster']} / {provenance['event_split']} / "
            f"{provenance['xbd_tier']}.\n"
            f"- **UID:** `{provenance['xbd_uid']}`.\n"
            f"- **Metadata buildings:** {counts['N_total']} total; {counts['N_intact']} intact, "
            f"{counts['N_minor']} minor, {counts['N_major']} major, {counts['N_destroyed']} destroyed, "
            f"{counts['N_unclassified']} unclassified.\n\n"
        )
    accuracy = summary["accuracy"]
    accuracy_text = "Not measured; no ground-truth raster was supplied."
    if accuracy.get("measured"):
        accuracy_text = (
            f"Measured on {accuracy['valid_pixel_count']:,} unmasked pixels. "
            "Class-wise precision, recall, F1, IoU, and the confusion matrix are in `run_summary.json`."
        )
    path.write_text(
        "# xBD-S12 smoke test\n\n"
        f"Command:\n\n```sh\n{command}\n```\n\n"
        f"Inputs:\n{input_lines}\n\n"
        f"{patch_metadata}"
        f"{provenance_text}"
        "## Outputs\n\n"
        "- `damage_map.tif`: georeferenced prediction. Values 0, 1, and 2 mean Background, Intact, and Damaged; 99 is nodata.\n"
        "- `damage_map.png`: color visualization with the repository's class legend.\n"
        "- `localization_probability.tif` and `localization_mask.tif`: continuous probabilities and threshold-0.5 mask.\n"
        "- `localization_mask.png`: localization visualization for the dashboard.\n"
        "- `run_summary.json`: input checks, model IDs/configuration, runtime, class counts, and validation details.\n\n"
        "## Predictions\n\n"
        f"- Localization: {summary['localization']['building_pixels']:,} pixels "
        f"({summary['localization']['building_percent']:.2f}%), maximum probability "
        f"{summary['localization']['maximum_probability']:.6f}, mean probability "
        f"{summary['localization']['mean_probability']:.6f}.\n"
        "- These are model outputs, not verified building labels.\n\n"
        f"## Accuracy\n\n{accuracy_text}\n\n"
        "This test checks execution and visual plausibility only unless aligned ground truth was supplied. "
        "A visually plausible map is not evidence of predictive accuracy. xBD-S12 targets building damage "
        "assessment from pre/post Sentinel-1 and Sentinel-2 imagery; it does not guarantee reliable predictions "
        "for every event, region, or acquisition.\n",
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    collisions = [output_dir / name for name in OUTPUT_NAMES if (output_dir / name).exists()]
    if collisions:
        raise FileExistsError(f"Refusing to overwrite existing output(s): {', '.join(map(str, collisions))}")

    source_provenance = None
    provenance_path = args.acquisition_metadata
    if args.preprocessing_manifest is not None:
        if any((args.s1_pre, args.s1_post, args.s2_pre, args.s2_post, args.acquisition_metadata)):
            raise ValueError("--preprocessing-manifest cannot be combined with explicit raster paths or --acquisition-metadata.")
        if args.preprocessed_dir is None:
            raise ValueError("--preprocessed-dir is required with --preprocessing-manifest.")
        source_provenance, prepared_paths, provenance_path = _manifest_prepared_inputs(
            args.preprocessing_manifest,
            args.preprocessed_dir,
        )
        validation = source_provenance.get("model_input_validation", {})
        if not validation.get("inference_compatible", False):
            errors = validation.get("errors", [])
            raise ValueError(
                "Preprocessing metadata marks these inputs unsafe for the pretrained inference loader. "
                f"Invalid pixels are not filled or treated as observations. Details: {errors}"
            )
        args.s1_pre = prepared_paths["s1_pre"]
        args.s1_post = prepared_paths["s1_post"]
        args.s2_pre = prepared_paths["s2_pre"]
        args.s2_post = prepared_paths["s2_post"]
    else:
        direct_paths = (args.s1_pre, args.s1_post, args.s2_pre, args.s2_post)
        if any(path is None for path in direct_paths):
            raise ValueError(
                "Provide all four raster inputs (--s1-pre, --s1-post, --s2-pre, --s2-post) or use --preprocessing-manifest with --preprocessed-dir."
            )
        if args.preprocessed_dir is not None:
            raise ValueError("--preprocessed-dir can only be used with --preprocessing-manifest.")

    paths = {
        "s1-pre": args.s1_pre,
        "s1-post": args.s1_post,
        "s2-pre": args.s2_pre,
        "s2-post": args.s2_post,
    }
    input_metadata, (height, width) = _check_aligned_grid(paths)
    if args.ground_truth is not None:
        _validate_ground_truth_grid(args.ground_truth, args.s2_pre)
    if args.acquisition_metadata is not None:
        if not args.acquisition_metadata.is_file():
            raise FileNotFoundError(f"Acquisition metadata file does not exist: {args.acquisition_metadata}")
        source_provenance = json.loads(args.acquisition_metadata.read_text(encoding="utf-8"))
        sources = source_provenance.get("sources")
        expected_sources = {"s1_pre", "s1_post", "s2_pre", "s2_post"}
        if not isinstance(sources, dict) or set(sources) != expected_sources:
            raise ValueError(f"Acquisition metadata must describe exactly these source roles: {sorted(expected_sources)}.")
        for role, source in sources.items():
            if not source.get("acquisition_date") or not (source.get("scene_id") or source.get("product_id") or source.get("tile_id")):
                raise ValueError(f"Acquisition metadata is missing the date or source identifier for {role}.")

    start = time.perf_counter()
    infer = InferenceFromHub()
    prediction = infer.run_inference(
        fp_s2_pre=args.s2_pre,
        fp_s2_post=args.s2_post,
        fp_s1_pre=args.s1_pre,
        fp_s1_post=args.s1_post,
    )
    runtime_seconds = time.perf_counter() - start

    prediction = np.asarray(prediction)
    if prediction.shape != (height, width):
        raise ValueError(f"Inference returned shape {prediction.shape}; expected {(height, width)}.")
    if not np.issubdtype(prediction.dtype, np.integer):
        raise ValueError(f"Inference returned non-integer class values with dtype {prediction.dtype}.")

    invalid_values = sorted(set(np.unique(prediction).tolist()) - set(CLASSES))
    classes_present, counts = np.unique(prediction, return_counts=True)
    class_counts = {
        str(class_id): {
            "name": CLASSES.get(int(class_id), "Invalid"),
            "pixels": int(count),
            "percent": float(100 * count / prediction.size),
        }
        for class_id, count in zip(classes_present, counts, strict=True)
    }
    for class_id, class_name in CLASSES.items():
        class_counts.setdefault(str(class_id), {"name": class_name, "pixels": 0, "percent": 0.0})

    all_nodata = bool(np.all(prediction == 99))
    localization_start = time.perf_counter()
    localization_probability = _predict_localization_probability(infer, paths)
    localization_runtime_seconds = time.perf_counter() - localization_start
    if not np.array_equal(localization_probability > 0.5, np.isin(prediction, [1, 2])):
        raise RuntimeError("Localization probability threshold mask does not match the damage-map building pixels.")
    output_dir.mkdir(parents=True, exist_ok=True)
    localization = _save_localization_outputs(localization_probability, args.s2_pre, output_dir)
    localization["runtime_seconds"] = localization_runtime_seconds

    output_dir.mkdir(parents=True, exist_ok=True)
    damage_map_path = output_dir / "damage_map.tif"
    with rasterio.open(args.s2_pre) as reference:
        profile = reference.profile.copy()
        profile.update(
            driver="GTiff",
            count=1,
            dtype="uint8",
            nodata=99,
            compress="deflate",
            predictor=2,
        )
        with rasterio.open(damage_map_path, "w", **profile) as output:
            output.write(prediction.astype(np.uint8), 1)
            output.update_tags(
                class_0=CLASSES[0],
                class_1=CLASSES[1],
                class_2=CLASSES[2],
                nodata_class=CLASSES[99],
                source="official prs-eth/xbd-s12 inference implementation",
            )

    png_path = output_dir / "damage_map.png"
    _write_visualization(prediction, png_path)
    accuracy = (
        _ground_truth_metrics(args.ground_truth, prediction, args.s2_pre)
        if args.ground_truth is not None
        else {"measured": False, "reason": "No ground-truth raster was supplied; predictive accuracy is unverified."}
    )
    summary = {
        "inputs": input_metadata,
        "model_configuration": {
            "inference_api": "src.inference.from_hub.InferenceFromHub",
            "localization_checkpoints": DEFAULT_LOC_MODELS,
            "damage_checkpoints": DEFAULT_DMG_MODELS,
            "localization_ensemble_size": len(DEFAULT_LOC_MODELS),
            "damage_ensemble_size": len(DEFAULT_DMG_MODELS),
            "localization_architectures": sorted({type(model).__name__ for model in infer.model_locs}),
            "damage_architectures": sorted({type(model).__name__ for model in infer.model_dmgs}),
            "patch_size_pixels": PATCH_SIZE,
            "sampler": "PreChippedGeoSampler" if (height, width) == (PATCH_SIZE, PATCH_SIZE) else "GridGeoSampler",
            "padding_pixels": 0 if (height, width) == (PATCH_SIZE, PATCH_SIZE) else PADDING,
            "configured_padding_pixels": PADDING,
            "normalization": "per-checkpoint 1st/99th percentile statistics; values clamped to [0, 1]",
            "normalization_statistics": infer._stats,
            "runtime_device": str(infer.device),
        },
        "source_provenance_path": str(provenance_path.resolve()) if provenance_path else None,
        "source_provenance": source_provenance,
        "runtime_seconds_model_load_and_inference": runtime_seconds,
        "localization": localization,
        "output": {
            "geotiff": str(damage_map_path.resolve()),
            "png": str(png_path.resolve()),
            "localization_probability_map": localization["probability_map"],
            "localization_binary_mask": localization["binary_mask"],
            "localization_mask_png": localization["mask_png"],
            "width": width,
            "height": height,
            "crs": input_metadata["s2-pre"]["crs"],
            "transform": input_metadata["s2-pre"]["transform"],
            "class_values": sorted(int(value) for value in classes_present),
            "class_counts": class_counts,
            "invalid_prediction_values": invalid_values,
            "contains_only_nodata": all_nodata,
        },
        "validation": {
            "inputs_aligned_and_compatible": True,
            "predicted_values_valid": not invalid_values,
            "output_readable_geotiff": True,
            "georeferencing_preserved": True,
            "contains_only_nodata": all_nodata,
            "localization_mask_matches_damage_map": True,
        },
        "accuracy": accuracy,
    }

    with rasterio.open(damage_map_path) as saved, rasterio.open(args.s2_pre) as reference:
        if saved.shape != (height, width) or saved.crs != reference.crs:
            raise RuntimeError("Saved prediction GeoTIFF failed its shape/CRS verification.")
        if not np.allclose(tuple(saved.transform), tuple(input_metadata["s2-pre"]["transform"]), rtol=0.0, atol=1e-8):
            raise RuntimeError("Saved prediction GeoTIFF failed its transform verification.")
        if not np.array_equal(saved.read(1), prediction.astype(np.uint8)):
            raise RuntimeError("Saved prediction GeoTIFF pixels did not match the inference result.")

    summary_path = output_dir / "run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    command = shlex.join([sys.executable, *sys.argv])
    _write_readme(output_dir / "README.md", command, input_metadata, summary)

    print(f"Inputs: {', '.join(item['path'] for item in input_metadata.values())}")
    print(
        f"Models: {len(DEFAULT_LOC_MODELS)} localization + {len(DEFAULT_DMG_MODELS)} damage checkpoints; "
        f"device={infer.device}; runtime={runtime_seconds:.2f}s"
    )
    print(f"Output: {width}x{height}; class counts={json.dumps(class_counts, sort_keys=True)}")
    print(f"Invalid prediction values: {invalid_values or 'none'}; contains only nodata: {all_nodata}")
    print(f"Accuracy measured: {accuracy['measured']}")
    print(f"Artifacts: {output_dir}")
    return 1 if invalid_values or all_nodata else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, FileNotFoundError, OSError, ValueError, RuntimeError, rasterio.errors.RasterioError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error
