"""Discovery and validation of saved xBD-S12 inference outputs."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
import rasterio

from src.application.dataset import ROOT, event_name, load_metadata

OUTPUT_ROOT = ROOT / "outputs"
REQUIRED_OUTPUTS = (
    "damage_map.png",
    "damage_map.tif",
    "localization_probability.tif",
    "localization_mask.tif",
    "localization_mask.png",
    "run_summary.json",
    "acquisition_metadata.json",
    "execution.log",
)


def output_candidates(uid: str) -> list[Path]:
    """Return known output locations, preferring the complete dated Nepal run."""
    app_root = OUTPUT_ROOT / "disaster_assessment"
    candidates = [
        *sorted(app_root.glob(f"{uid}_*"), reverse=True),
        app_root / uid,
        OUTPUT_ROOT / "xbd_s12_validation" / uid,
    ]
    if uid == "nepal-flooding_00000209":
        candidates.extend(sorted(OUTPUT_ROOT.glob(f"nepal_flooding_inference_*/{uid}"), reverse=True))
    unique: list[Path] = []
    for path in candidates:
        if path.is_dir() and path not in unique:
            unique.append(path)
    return unique


def _read_valid_result(output_dir: Path, uid: str) -> dict | None:
    """Return a result only when its required artifacts and rasters are valid."""
    if not all((output_dir / name).is_file() for name in REQUIRED_OUTPUTS):
        return None
    try:
        if (output_dir / "damage_map.png").read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
            return None

        summary = json.loads((output_dir / "run_summary.json").read_text(encoding="utf-8"))
        acquisition = json.loads((output_dir / "acquisition_metadata.json").read_text(encoding="utf-8"))
        if summary.get("model_configuration", {}).get("inference_api") != "src.inference.from_hub.InferenceFromHub":
            return None
        if acquisition.get("xbd_uid") != uid:
            return None

        raster_paths = {
            "damage": output_dir / "damage_map.tif",
            "probability": output_dir / "localization_probability.tif",
            "mask": output_dir / "localization_mask.tif",
        }
        arrays = {}
        reference = None
        for key, path in raster_paths.items():
            with rasterio.open(path) as src:
                if src.count != 1 or src.crs is None or src.width < 1 or src.height < 1:
                    return None
                grid = (src.width, src.height, src.crs, src.transform)
                if reference is None:
                    reference = grid
                elif grid[:3] != reference[:3] or not np.allclose(
                    tuple(grid[3]), tuple(reference[3]), rtol=0.0, atol=1e-8
                ):
                    return None
                array = src.read(1)
                if key == "probability" and not np.isfinite(array).all():
                    return None
                arrays[key] = array

        damage = arrays["damage"]
        if not np.isin(damage, (0, 1, 2, 99)).all():
            return None
        if not np.isin(arrays["mask"], (0, 1, 99)).all():
            return None

        values, counts = np.unique(damage, return_counts=True)
        pixel_counts = {int(value): int(count) for value, count in zip(values, counts, strict=True)}
        for class_id in (0, 1, 2, 99):
            pixel_counts.setdefault(class_id, 0)

        probability_png = _probability_png_uri(arrays["probability"])
        sources = acquisition.get("sources", {})
        return {
            "uid": uid,
            "output_dir": str(output_dir.relative_to(ROOT)),
            "damage_map_url": f"/files/{output_dir.relative_to(ROOT) / 'damage_map.png'}",
            "damage_map_tif_url": f"/files/{output_dir.relative_to(ROOT) / 'damage_map.tif'}",
            "localization_mask_url": f"/files/{output_dir.relative_to(ROOT) / 'localization_mask.tif'}",
            "localization_mask_png_url": f"/files/{output_dir.relative_to(ROOT) / 'localization_mask.png'}"
            if (output_dir / "localization_mask.png").is_file()
            else None,
            "localization_probability_url": probability_png,
            "pixel_counts": {
                "background": pixel_counts[0],
                "intact": pixel_counts[1],
                "damaged": pixel_counts[2],
                "masked": pixel_counts[99],
            },
            "localization": summary.get("localization", {}),
            "runtime_seconds": summary.get("runtime_seconds_model_load_and_inference"),
            "acquisition": {
                "s1_pre": sources.get("s1_pre", {}),
                "s1_post": sources.get("s1_post", {}),
                "s2_pre": sources.get("s2_pre", {}),
                "s2_post": sources.get("s2_post", {}),
            },
            "event_split": acquisition.get("event_split"),
            "tier": acquisition.get("xbd_tier"),
        }
    except (OSError, ValueError, KeyError, json.JSONDecodeError, rasterio.errors.RasterioError):
        return None


def find_valid_result(uid: str) -> dict | None:
    """Find the first valid result for a patch without counting duplicate runs."""
    for output_dir in output_candidates(uid):
        result = _read_valid_result(output_dir, uid)
        if result is not None:
            return result
    return None


def list_ready_events() -> list[dict]:
    """List only events with at least one complete, valid saved inference result."""
    rows = load_metadata()
    event_by_uid = {row["xbd_uid"]: row["disaster"] for row in rows}
    uid_by_event: dict[str, set[str]] = {}
    for uid, event_id in event_by_uid.items():
        uid_by_event.setdefault(event_id, set()).add(uid)

    candidate_dirs = []
    for parent in (OUTPUT_ROOT / "xbd_s12_validation", OUTPUT_ROOT / "disaster_assessment"):
        if parent.is_dir():
            candidate_dirs.extend(path for path in parent.iterdir() if path.is_dir())
    candidate_dirs.extend(
        path for run_dir in OUTPUT_ROOT.glob("nepal_flooding_inference_*") if run_dir.is_dir() for path in run_dir.iterdir() if path.is_dir()
    )

    ready_uids: set[str] = set()
    for output_dir in candidate_dirs:
        provenance_path = output_dir / "acquisition_metadata.json"
        try:
            uid = json.loads(provenance_path.read_text(encoding="utf-8")).get("xbd_uid")
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if uid not in event_by_uid or uid in ready_uids:
            continue
        if _read_valid_result(output_dir, uid) is not None:
            ready_uids.add(uid)

    ready_counts: dict[str, int] = {}
    for uid in ready_uids:
        event_id = event_by_uid[uid]
        ready_counts[event_id] = ready_counts.get(event_id, 0) + 1

    return [
        {"id": event_id, "name": event_name(event_id), "patch_count": ready_counts[event_id]}
        for event_id in sorted(ready_counts)
    ]


def _probability_png_uri(probability: np.ndarray) -> str:
    """Render the saved probability values to an in-memory PNG for the browser."""
    import matplotlib.pyplot as plt

    image = io.BytesIO()
    plt.imsave(image, probability, cmap="magma", vmin=0.0, vmax=1.0, format="png")
    return "data:image/png;base64," + base64.b64encode(image.getvalue()).decode("ascii")