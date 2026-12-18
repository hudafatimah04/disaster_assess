import json
import tempfile
from functools import reduce
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as tdata
from shapely import Geometry
from tqdm import tqdm

try:
    import rasterio
except ImportError:  # pragma: no cover - optional in lightweight test environments
    rasterio = None

try:
    import rioxarray as rxr
except ImportError:  # pragma: no cover
    rxr = None

try:
    from torchgeo.datasets import stack_samples
    from torchgeo.samplers import GridGeoSampler, PreChippedGeoSampler
except ImportError:  # pragma: no cover - optional in lightweight test environments
    stack_samples = None
    GridGeoSampler = None
    PreChippedGeoSampler = None

from src.constants import CLASSES, S1_BANDS, S2_BANDS
from src.inference.from_file import SingleRasterDataset, validate_inference_inputs
from src.inference.utils import prepare_output, save_output_as_input, stitch_prediction_to_output
from src.utils.geometry import reproject_geo

try:
    from src.models.siamese import SiameseUnetLateFusion
    from src.models.unet import UNetWithInputSkip
except ImportError:  # pragma: no cover - optional when segmentation_models_pytorch is absent
    SiameseUnetLateFusion = None  # type: ignore[assignment,misc]
    UNetWithInputSkip = None  # type: ignore[assignment,misc]

# Names of models inside the HuggingFace repo (see https://huggingface.co/collections/prs-eth/xbd-s12)
DEFAULT_LOC_MODELS = ["prs-eth/xbd-s12_loc_seed1", "prs-eth/xbd-s12_loc_seed2", "prs-eth/xbd-s12_loc_seed3"]
DEFAULT_DMG_MODELS = ["prs-eth/xbd-s12_dmg_seed1", "prs-eth/xbd-s12_dmg_seed2", "prs-eth/xbd-s12_dmg_seed3"]
MASKED_CLASS_ID = next((k for k, v in CLASSES.items() if v == "Masked"), 99)


def _forward_model_list(img: torch.Tensor, models: list[nn.Module], model_type: str) -> torch.Tensor:
    if model_type == "unet":
        logits = [model(img) for model in models]
        return torch.stack(logits).mean(dim=0)
    if model_type == "siamese":
        if img.shape[1] % 2 != 0:
            raise ValueError(f"Siamese models require an even stacked channel count, got {img.shape[1]}.")
        half = img.shape[1] // 2
        img_pre = img[:, :half]
        img_post = img[:, half:]
        logits = [model(img_pre, img_post) for model in models]
        return torch.stack(logits).mean(dim=0)
    raise ValueError(f"Unknown model type: {model_type}")


@torch.no_grad()
def predict_array_with_masks(
    img: torch.Tensor,
    model_locs: list[nn.Module],
    model_dmgs: list[nn.Module],
    *,
    loc_model_type: str = "unet",
    dmg_model_type: str = "unet",
    valid_mask: torch.Tensor | None = None,
    allow_masked_pixels: bool = False,
    masked_class_id: int = MASKED_CLASS_ID,
) -> np.ndarray:
    """Run localization + damage ensembles on a tensor batch and stamp class 99 on masked pixels."""
    sanitized = torch.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
    if valid_mask is not None:
        if not allow_masked_pixels and not bool(valid_mask.all()):
            invalid_count = int((~valid_mask).sum().item())
            raise ValueError(f"Masked pixels ({invalid_count}) are rejected unless allow_masked_pixels=True.")
        sanitized = torch.where(valid_mask.unsqueeze(1), sanitized, torch.zeros_like(sanitized))

    logits_loc = _forward_model_list(sanitized, model_locs, loc_model_type)
    logits_dmg = _forward_model_list(sanitized, model_dmgs, dmg_model_type)

    preds_loc = (torch.sigmoid(logits_loc) > 0.5).long().squeeze(1)
    preds_dmg = torch.argmax(logits_dmg[:, 1:], dim=1) + 1
    preds_dmg[preds_loc == 0] = 0
    if valid_mask is not None and allow_masked_pixels:
        preds_dmg[~valid_mask] = masked_class_id
    return preds_dmg.cpu().numpy().astype(np.uint8, copy=False)


class InferenceFromHub:
    """End-to-end inference pipeline from HuggingFace."""

    def __init__(
        self,
        loc_models: list[str] | None = None,
        dmg_models: list[str] | None = None,
        patch_size: int = 128,
        padding: int = 32,
        stats: dict[str, Any] | None = None,
    ):
        """
        Inference from HuggingFace Hub or local validated checkpoints.

        Args:
            loc_models (list[str]): List of localization model names or local directories.
                Defaults to the three seeds shipped in HF (prs-eth/xbd-s12_loc_seedX).
            dmg_models (list[str]): List of damage model names or local directories.
                Defaults to the three seeds shipped in HF (prs-eth/xbd-s12_dmg_seedX).
            patch_size (int): Spatial size of inference tiles (pixels). Defaults to 128.
            padding (int): Overlap padding to remove tile-boundary artifacts. Defaults to 32.
            stats (dict | None): Optional preloaded normalization stats override.
        """
        self.patch_size = patch_size
        self.padding = padding
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        loc_models = list(loc_models) if loc_models else DEFAULT_LOC_MODELS
        dmg_models = list(dmg_models) if dmg_models else DEFAULT_DMG_MODELS

        # ── Load localization models ───────────────────────────────────────────
        print(f"Loading {len(loc_models)} localization model(s) ...")
        self.model_locs = [self._load_model(model_name, "loc").to(self.device).eval() for model_name in loc_models]

        # ── Load damage models ─────────────────────────────────────────────────
        print(f"Loading {len(dmg_models)} damage model(s) ...")
        self.model_dmgs = [self._load_model(model_name, "dmg").to(self.device).eval() for model_name in dmg_models]
        print("All models loaded.")

        # ── Load normalization stats ───────────────────────────────────────────
        self._stats = stats if stats is not None else getattr(self.model_locs[0], "normalization_stats", {})
        print("Stats loaded from model config.")

    def run_inference(
        self,
        fp_s2_pre: str | Path,
        fp_s2_post: str | Path,
        fp_s1_pre: str | Path,
        fp_s1_post: str | Path,
        output_fp: str | Path = None,
        geo: Geometry = None,
    ):
        """
        Run damage assessment inference on Sentinel images.

        All Sentinel images must have been preprocessed at 4m resolution. If a output path is given, the damage map
        will be saved as a GeoTIFF. Optionally, the output can be clipped to a provided geometry when saved by passing
        a shapely geometry in `geo`.

        Args:
            fp_s2_pre (str | Path): Path to Sentinel-2 pre-event image.
            fp_s2_post (str | Path): Path to Sentinel-2 post-event image.
            fp_s1_pre (str | Path): Path to Sentinel-1 pre-event image.
            fp_s1_post (str | Path): Path to Sentinel-1 post-event image.
            output_fp (str | Path): Path to output GeoTIFF that will be written. Defaults to None (no file will be written).
            geo (Geometry, optional): If provided, the output is clipped to this geometry when saved. Defaults to None.
        """

        # Check input files
        fp_s2_pre, fp_s2_post = Path(fp_s2_pre), Path(fp_s2_post)
        fp_s1_pre, fp_s1_post = Path(fp_s1_pre), Path(fp_s1_post)
        for fp in [fp_s2_pre, fp_s2_post, fp_s1_pre, fp_s1_post]:
            assert fp.exists(), f"File not found: {fp}"
        validate_inference_inputs(
            {
                "s1_pre": fp_s1_pre,
                "s1_post": fp_s1_post,
                "s2_pre": fp_s2_pre,
                "s2_post": fp_s2_post,
            },
            patch_size=self.patch_size,
        )

        # Check output file (to prevent accidental overwriting)
        if output_fp is not None:
            output_fp = Path(output_fp)
            if output_fp.exists():
                print(f"Output file {output_fp} already exists. Please provide a different path or remove the existing file.")
                return

        # Create datasets from files
        ds_s1_pre = SingleRasterDataset(str(fp_s1_pre), all_bands=S1_BANDS, transforms=NormalizeSentinel("s1", self._stats))
        ds_s1_post = SingleRasterDataset(str(fp_s1_post), all_bands=S1_BANDS, transforms=NormalizeSentinel("s1", self._stats))
        ds_s2_pre = SingleRasterDataset(str(fp_s2_pre), all_bands=S2_BANDS, transforms=NormalizeSentinel("s2", self._stats))
        ds_s2_post = SingleRasterDataset(str(fp_s2_post), all_bands=S2_BANDS, transforms=NormalizeSentinel("s2", self._stats))
        ds = reduce(lambda x, y: x & y, [ds_s1_pre, ds_s2_pre, ds_s1_post, ds_s2_post])

        # Native chips are already complete windows; avoid sampling padded tiles beyond their extent.
        stride = self.patch_size - 2 * self.padding
        with rasterio.open(fp_s2_pre) as src:
            is_single_chip = src.width == self.patch_size and src.height == self.patch_size
        if is_single_chip:
            sampler = PreChippedGeoSampler(ds)
        else:
            sampler = GridGeoSampler(ds, size=self.patch_size, stride=stride)
        dataloader = tdata.DataLoader(ds, sampler=sampler, batch_size=4, num_workers=4, collate_fn=stack_samples)
        print(f"Dataloader: {len(dataloader)} batches")

        # Prepare the output array with correct georeferencing info
        output, (offset_h, offset_v), transform = prepare_output(fp_s2_pre, bbox=None, verbose=1, n_channels=1, dtype=np.uint8)

        # Inference (predict -> ensmeble -> postprocess -> stitch into output)
        with torch.no_grad():
            for batch in tqdm(dataloader, total=len(dataloader)):
                bboxes = batch["bounds"]
                img = batch["image"].to(self.device)

                # Ensemble forward pass
                logits_loc = self._forward_ensemble(img, self.model_locs, "loc")
                logits_dmg = self._forward_ensemble(img, self.model_dmgs, "dmg")

                # From logits to localization mask and damage classes
                preds_loc = (torch.sigmoid(logits_loc) > 0.5).long().squeeze(1)
                preds_dmg = torch.argmax(logits_dmg[:, 1:], dim=1) + 1
                preds_dmg[preds_loc == 0] = 0
                preds = preds_dmg.cpu().numpy()

                # Stitch batch predictions into the output raster
                output = stitch_prediction_to_output(
                    preds,
                    bboxes,
                    output,
                    transform,
                    patch_size=self.patch_size,
                    padding=self.padding,
                    offset_h=offset_h,
                    offset_v=offset_v,
                )

        # If no output path is given, return the output array
        if output_fp is None:
            return output

        # Save the output raster, optionally clipped to the provided geometry
        output_fp.parent.mkdir(parents=True, exist_ok=True)
        if geo is not None:
            cutline_wkt = reproject_geo(geo, "EPSG:4326", rxr.open_rasterio(fp_s2_pre).rio.crs).wkt
        else:
            cutline_wkt = None
        save_output_as_input(output, output_fp=output_fp, target_image_path=fp_s2_pre, cutline_wkt=cutline_wkt)
        print(f"Damage map saved → {output_fp}")

    def run_inference_for_roles(
        self,
        role_paths: dict[str, str | Path],
        *,
        output_fp: str | Path | None = None,
        localization_output_fp: str | Path | None = None,
        geo: Geometry | None = None,
        sensor_mode: str = "paired",
        allow_masked_pixels: bool = False,
        allow_unvalidated_sar_placeholder: bool = False,
        sar_placeholder_value: float = 0.5,
        force_full_predictions: bool = False,
    ) -> dict[str, Any]:
        """Run role-based inference, optionally filling invalid pixels for full-grid predictions."""
        if not force_full_predictions:
            return self._run_inference_for_roles(
                role_paths,
                output_fp=output_fp,
                localization_output_fp=localization_output_fp,
                geo=geo,
                sensor_mode=sensor_mode,
                allow_masked_pixels=allow_masked_pixels,
                allow_unvalidated_sar_placeholder=allow_unvalidated_sar_placeholder,
                sar_placeholder_value=sar_placeholder_value,
            )

        canonical_order = ("s1_pre", "s2_pre", "s1_post", "s2_post")
        source_paths = {role: Path(role_paths[role]) for role in canonical_order if role in role_paths}
        if not source_paths:
            raise ValueError("role_paths cannot be empty.")
        for role, path in source_paths.items():
            if not path.is_file():
                raise FileNotFoundError(f"Inference input file for {role} not found: {path}")

        with tempfile.TemporaryDirectory(prefix="xbd_s12_imputed_inputs_") as temporary_dir:
            filled_paths: dict[str, Path] = {}
            input_imputation: dict[str, dict[str, int | float | str]] = {}
            for role, path in source_paths.items():
                filled = self._write_imputed_input(path, role, Path(temporary_dir))
                filled_paths[role] = filled
                with rasterio.open(filled) as dataset:
                    tags = dataset.tags()
                if int(tags["invalid_pixel_count"]) > 0:
                    input_imputation[role] = {
                        "invalid_pixel_count": int(tags["invalid_pixel_count"]),
                        "total_pixel_count": int(tags["total_pixel_count"]),
                        "imputed_pixel_percent": float(tags["imputed_pixel_percent"]),
                        "method": tags["imputation_method"],
                    }
            return self._run_inference_for_roles(
                filled_paths,
                output_fp=output_fp,
                localization_output_fp=localization_output_fp,
                geo=geo,
                sensor_mode=sensor_mode,
                allow_masked_pixels=allow_masked_pixels,
                allow_unvalidated_sar_placeholder=allow_unvalidated_sar_placeholder,
                sar_placeholder_value=sar_placeholder_value,
                _validity_paths=source_paths,
                _input_imputation=input_imputation,
            )

    def _run_inference_for_roles(
        self,
        role_paths: dict[str, str | Path],
        *,
        output_fp: str | Path | None = None,
        localization_output_fp: str | Path | None = None,
        geo: Geometry | None = None,
        sensor_mode: str = "paired",
        allow_masked_pixels: bool = False,
        allow_unvalidated_sar_placeholder: bool = False,
        sar_placeholder_value: float = 0.5,
        _validity_paths: dict[str, str | Path] | None = None,
        _input_imputation: dict[str, dict[str, int | float | str]] | None = None,
    ) -> dict[str, Any]:
        """Run 4-input, validated unimodal, or opt-in SAR-placeholder inference with optional class-99 masks."""
        if rasterio is None or stack_samples is None or GridGeoSampler is None:
            raise ImportError("rasterio and torchgeo are required to execute tiled GeoTIFF inference.")

        canonical_order = ("s1_pre", "s2_pre", "s1_post", "s2_post")
        active_roles = tuple(role for role in canonical_order if role in role_paths)
        if not active_roles:
            raise ValueError("role_paths cannot be empty.")
        if allow_unvalidated_sar_placeholder and active_roles != ("s2_pre", "s2_post"):
            raise ValueError(
                "allow_unvalidated_sar_placeholder requires active_roles == ('s2_pre', 's2_post')."
            )
        effective_allow_masked = allow_masked_pixels and not bool(_input_imputation)

        resolved_paths = {role: Path(role_paths[role]) for role in active_roles}
        validity_paths = (
            {role: Path(_validity_paths[role]) for role in active_roles}
            if _validity_paths is not None
            else resolved_paths
        )
        for role, fp in resolved_paths.items():
            if not fp.exists():
                raise FileNotFoundError(f"Inference input file for {role} not found: {fp}")

        validate_inference_inputs(
            resolved_paths,
            patch_size=self.patch_size,
            required_roles=active_roles,
            allow_masked_pixels=effective_allow_masked,
        )

        if output_fp is not None:
            output_fp = Path(output_fp)
            if output_fp.exists():
                raise FileExistsError(f"Output file {output_fp} already exists; refusing to overwrite.")
        if localization_output_fp is not None:
            localization_output_fp = Path(localization_output_fp)
            if localization_output_fp.exists():
                raise FileExistsError(
                    f"Localization output file {localization_output_fp} already exists; refusing to overwrite."
                )

        datasets = []
        for role in active_roles:
            sensor = "s1" if role.startswith("s1") else "s2"
            bands = S1_BANDS if sensor == "s1" else S2_BANDS
            norm = NormalizeSentinel(sensor, self._stats, replace_nonfinite_with_zero=effective_allow_masked)
            datasets.append(SingleRasterDataset(str(resolved_paths[role]), all_bands=bands, transforms=norm, cache=not bool(_input_imputation)))
        ds = reduce(lambda x, y: x & y, datasets)

        reference_fp = resolved_paths.get("s2_pre") or resolved_paths[active_roles[0]]
        stride = self.patch_size - 2 * self.padding
        combined_valid: np.ndarray | None = None
        with rasterio.open(reference_fp) as src:
            is_single_chip = src.width == self.patch_size and src.height == self.patch_size
        for role in active_roles:
            with rasterio.open(validity_paths[role]) as src:
                role_valid = np.all(src.read_masks() > 0, axis=0) & np.all(np.isfinite(src.read()), axis=0)
                combined_valid = role_valid if combined_valid is None else (combined_valid & role_valid)

        sampler = PreChippedGeoSampler(ds) if is_single_chip else GridGeoSampler(ds, size=self.patch_size, stride=stride)
        dataloader = tdata.DataLoader(ds, sampler=sampler, batch_size=4, num_workers=0, collate_fn=stack_samples)

        output, (offset_h, offset_v), transform = prepare_output(
            reference_fp, bbox=None, verbose=1, n_channels=1, dtype=np.uint8
        )
        loc_output = (
            prepare_output(reference_fp, bbox=None, verbose=0, n_channels=1, dtype=np.uint8)[0]
            if localization_output_fp is not None
            else None
        )

        with torch.no_grad():
            for batch in tqdm(dataloader, total=len(dataloader)):
                bboxes = batch["bounds"]
                img = batch["image"].to(self.device)
                img = torch.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
                if allow_unvalidated_sar_placeholder:
                    if img.shape[1] != 24:
                        raise ValueError(
                            f"Expected 24 stacked Sentinel-2 channels before SAR placeholder injection, got {img.shape[1]}."
                        )
                    sar_fill = torch.full(
                        (img.shape[0], 2, img.shape[2], img.shape[3]),
                        float(sar_placeholder_value),
                        dtype=img.dtype,
                        device=img.device,
                    )
                    # Canonical xBD-S12 order: [s1_pre(2), s2_pre(12), s1_post(2), s2_post(12)]
                    img = torch.cat([sar_fill, img[:, :12], sar_fill, img[:, 12:]], dim=1)

                logits_loc = self._forward_ensemble(img, self.model_locs, "loc")
                logits_dmg = self._forward_ensemble(img, self.model_dmgs, "dmg")

                preds_loc = (torch.sigmoid(logits_loc) > 0.5).long().squeeze(1)
                preds_dmg = torch.argmax(logits_dmg[:, 1:], dim=1) + 1
                preds_dmg[preds_loc == 0] = 0
                preds = preds_dmg.cpu().numpy()

                output = stitch_prediction_to_output(
                    preds,
                    bboxes,
                    output,
                    transform,
                    patch_size=self.patch_size,
                    padding=self.padding,
                    offset_h=offset_h,
                    offset_v=offset_v,
                )
                if loc_output is not None:
                    loc_output = stitch_prediction_to_output(
                        preds_loc.cpu().numpy().astype(np.uint8, copy=False),
                        bboxes,
                        loc_output,
                        transform,
                        patch_size=self.patch_size,
                        padding=self.padding,
                        offset_h=offset_h,
                        offset_v=offset_v,
                    )

        masked_pixels = 0
        input_masked_pixels = 0
        total_pixels = int(output.shape[-2] * output.shape[-1])
        if combined_valid is not None:
            invalid_mask = ~combined_valid
            input_masked_pixels = int(np.count_nonzero(invalid_mask))
            if effective_allow_masked:
                masked_pixels = input_masked_pixels
                if output.ndim == 3:
                    output[:, invalid_mask] = MASKED_CLASS_ID
                else:
                    output[invalid_mask] = MASKED_CLASS_ID
                if loc_output is not None:
                    if loc_output.ndim == 3:
                        loc_output[:, invalid_mask] = MASKED_CLASS_ID
                    else:
                        loc_output[invalid_mask] = MASKED_CLASS_ID

        banner = (
            "UNVALIDATED EXPERIMENTAL PREVIEW (synthetic SAR placeholder)"
            if allow_unvalidated_sar_placeholder
            else None
        )
        output_tags = {
            "sensor_mode": sensor_mode,
            "validated": "false" if allow_unvalidated_sar_placeholder else "true",
            "experimental_sar_placeholder": "true" if allow_unvalidated_sar_placeholder else "false",
            "allow_masked_pixels": "true" if effective_allow_masked else "false",
        }
        if _input_imputation:
            output_tags.update(
                validated="false",
                force_full_imputation="true",
                input_imputation=json.dumps(_input_imputation, sort_keys=True),
                accuracy_warning=(
                    "Predictions include masked or non-finite input pixels filled with normalized midpoint values; "
                    "these predictions are not accuracy-validated."
                ),
            )
        if allow_unvalidated_sar_placeholder:
            output_tags["sar_placeholder_value"] = str(float(sar_placeholder_value))
            output_tags["provenance_warning"] = banner

        cutline_wkt = (
            reproject_geo(geo, "EPSG:4326", rxr.open_rasterio(reference_fp).rio.crs).wkt
            if geo is not None and rxr is not None
            else None
        )
        if output_fp is not None:
            output_fp.parent.mkdir(parents=True, exist_ok=True)
            save_output_as_input(output, output_fp=output_fp, target_image_path=reference_fp, cutline_wkt=cutline_wkt)
            with rasterio.open(output_fp, "r+") as dst:
                if _input_imputation and combined_valid is not None:
                    dst.write_mask(combined_valid)
                dst.update_tags(**output_tags)

        if localization_output_fp is not None and loc_output is not None:
            localization_output_fp.parent.mkdir(parents=True, exist_ok=True)
            save_output_as_input(
                loc_output, output_fp=localization_output_fp, target_image_path=reference_fp, cutline_wkt=cutline_wkt
            )
            with rasterio.open(localization_output_fp, "r+") as dst:
                if _input_imputation and combined_valid is not None:
                    dst.write_mask(combined_valid)
                dst.update_tags(**output_tags)

        cloud_obscured_percent = round(100.0 * input_masked_pixels / total_pixels, 4) if total_pixels else 0.0
        return {
            "output": output if output_fp is None else None,
            "output_path": str(output_fp.resolve()) if output_fp is not None else None,
            "localization_mask_path": str(localization_output_fp.resolve()) if localization_output_fp is not None else None,
            "sensor_mode": sensor_mode,
            "active_roles": list(active_roles),
            "allow_masked_pixels": bool(effective_allow_masked),
            "allow_unvalidated_sar_placeholder": bool(allow_unvalidated_sar_placeholder),
            "sar_placeholder_value": float(sar_placeholder_value) if allow_unvalidated_sar_placeholder else None,
            "validated": not allow_unvalidated_sar_placeholder and not _input_imputation,
            "provenance_banner": banner,
            "masked_pixels": masked_pixels,
            "imputed_pixels": input_masked_pixels if _input_imputation else 0,
            "total_pixels": total_pixels,
            "cloud_obscured_percent": cloud_obscured_percent,
            "force_full_predictions": bool(_input_imputation),
            "input_imputation": _input_imputation or {},
        }

    def _write_imputed_input(self, source_path: Path, role: str, output_dir: Path) -> Path:
        sensor = "s1" if role.startswith("s1") else "s2"
        lower = np.asarray(self._stats[sensor]["1st"], dtype=np.float32)
        upper = np.asarray(self._stats[sensor]["99th"], dtype=np.float32)
        if lower.shape != upper.shape or np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)) or np.any(upper <= lower):
            raise ValueError(f"Checkpoint normalization statistics are invalid for {sensor}.")
        fill_values = (lower + upper) / 2.0
        output_path = output_dir / f"{role}_filled.tif"
        with rasterio.open(source_path) as source:
            if source.count != len(fill_values):
                raise ValueError(f"{role} has {source.count} bands; checkpoint normalization expects {len(fill_values)}.")
            values = source.read().astype(np.float32, copy=False)
            masks = source.read_masks() > 0
            valid = np.all(masks, axis=0) & np.all(np.isfinite(values), axis=0)
            invalid = ~valid
            invalid_count = int(invalid.sum())
            total_count = int(invalid.size)
            filled = values.copy()
            filled[:, invalid] = fill_values[:, None]
            profile = source.profile.copy()
            profile.update(dtype="float32", nodata=None, compress="deflate")
            if not profile.get("tiled", False):
                profile.pop("blockxsize", None)
                profile.pop("blockysize", None)
            with rasterio.open(output_path, "w", **profile) as output:
                output.write(filled)
                output.write_mask(np.full(invalid.shape, 255, dtype=np.uint8))
                for index, description in enumerate(source.descriptions, start=1):
                    if description:
                        output.set_band_description(index, description)
                output.update_tags(
                    **source.tags(),
                    invalid_pixel_count=invalid_count,
                    total_pixel_count=total_count,
                    imputed_pixel_percent=100.0 * invalid_count / total_count if total_count else 0.0,
                    imputation_method="per-band checkpoint 1st/99th percentile midpoint (normalizes to 0.5)",
                )
        return output_path

    def _load_model(self, model_name: str, loc_dmg: str) -> torch.nn.Module:
        """Try to load the model as UNetWithInputSkip first, then fall back to SiameseUnetLateFusion if that fails (for backward compatibility)."""
        assert loc_dmg in ["loc", "dmg"], f"loc_dmg must be 'loc' or 'dmg', got {loc_dmg}"
        for model_class, model_type in zip([UNetWithInputSkip, SiameseUnetLateFusion], ["unet", "siamese"]):  # noqa B905
            try:
                model = model_class.from_pretrained(pretrained_model_name_or_path=model_name)
                self.__setattr__(f"model_{loc_dmg}", model_type)
                return model
            except Exception:
                # print(f"Error occurred while loading model {model_name} with {model_type}: {e}")
                continue
        else:
            raise ValueError("Could not load the model with either UNetWithInputSkip or SiameseUnetLateFusion architectures.")

    def _forward_ensemble(self, img: torch.Tensor, models: list[nn.Module], loc_dmg: str) -> torch.Tensor:
        """Forward pass through the ensemble of models and average the predictions."""
        assert loc_dmg in ["loc", "dmg"], f"loc_dmg must be 'loc' or 'dmg', got {loc_dmg}"
        model_name = self.__getattribute__(f"model_{loc_dmg}")
        return _forward_model_list(img, models, model_name)


class NormalizeSentinel:
    """Normalise a torchgeo sample using per-sensor 1st/99th percentile stats."""

    def __init__(self, sensor: str, stats: dict, *, replace_nonfinite_with_zero: bool = False):
        self.min_values = torch.tensor(stats[sensor]["1st"], dtype=torch.float32)
        self.max_values = torch.tensor(stats[sensor]["99th"], dtype=torch.float32)
        self.replace_nonfinite_with_zero = bool(replace_nonfinite_with_zero)

    def __call__(self, sample):
        img = sample["image"].to(torch.float32)
        img = (img - self.min_values[:, None, None]) / (self.max_values - self.min_values)[:, None, None]
        img = img.clamp(0, 1)
        if self.replace_nonfinite_with_zero:
            img = torch.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
        sample["image"] = img
        return sample


if __name__ == "__main__":
    from src.constants import DATA_PATH

    folder = DATA_PATH / "inference/palisades_wildfires"
    fp_s2_pre = folder / "s2_2024-11-28_11SLT_l2a_4m.tif"
    fp_s2_post = folder / "s2_2025-02-01_11SLT_l2a_4m.tif"
    fp_s1_pre = folder / "s1_2024-11-27_o137_4m.tif"
    fp_s1_post = folder / "s1_2025-02-07_o137_4m.tif"
    output_fp = folder / "output_from_hub_final.tif"

    infer = InferenceFromHub()
    infer.run_inference(fp_s2_pre, fp_s2_post, fp_s1_pre, fp_s1_post, output_fp)
