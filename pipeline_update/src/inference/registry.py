"""Declarative capability registry for disaster-assessment inference models."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    """Contract describing what inputs and modalities an inference model supports."""

    model_id: str
    aliases: tuple[str, ...]
    sensor_mode: str
    required_roles: tuple[str, ...]
    requires_pre_post_pair: bool
    supports_validity_masks: bool
    validated_on_xbd_s12: bool
    available: bool
    notes: str
    architecture: str = "unet"
    loc_checkpoints: tuple[str, ...] = ()
    dmg_checkpoints: tuple[str, ...] = ()
    normalization_stats: dict[str, Any] = field(default_factory=dict)
    manifest_path: str | None = None


MODEL_REGISTRY: tuple[ModelSpec, ...] = (
    ModelSpec(
        model_id="xbd-s12",
        aliases=("xbd-s12", "prs-eth/xbd-s12"),
        sensor_mode="paired",
        required_roles=("s1_pre", "s1_post", "s2_pre", "s2_post"),
        requires_pre_post_pair=True,
        supports_validity_masks=False,
        validated_on_xbd_s12=True,
        available=True,
        notes=(
            "Official six-checkpoint Sentinel-1 + Sentinel-2 bitemporal ensemble "
            "(prs-eth/xbd-s12_loc_seed1..3 and prs-eth/xbd-s12_dmg_seed1..3)."
        ),
    ),
    ModelSpec(
        model_id="xbd-s12-s2",
        aliases=("xbd-s12-s2", "optical-only", "s2-bitemporal"),
        sensor_mode="optical_pair",
        required_roles=("s2_pre", "s2_post"),
        requires_pre_post_pair=True,
        supports_validity_masks=True,
        validated_on_xbd_s12=False,
        available=False,
        notes=(
            "Planned Sentinel-2 bitemporal optical-only damage model (24 stacked / 12 Siamese channels). "
            "Not yet trained or validated on xBD-S12 held-out events."
        ),
    ),
    ModelSpec(
        model_id="xbd-s12-s1",
        aliases=("xbd-s12-s1", "sar-only", "s1-bitemporal"),
        sensor_mode="sar_pair",
        required_roles=("s1_pre", "s1_post"),
        requires_pre_post_pair=True,
        supports_validity_masks=False,
        validated_on_xbd_s12=False,
        available=False,
        notes=(
            "Planned Sentinel-1 bitemporal SAR-only damage model (4 stacked / 2 Siamese channels). "
            "Not yet trained or validated on xBD-S12 held-out events."
        ),
    ),
)


def load_validated_model_manifest(manifest_path: str | Path) -> ModelSpec | None:
    """Load a benchmarked model manifest from disk.

    A manifest only unlocks `available=True` and `validated_on_xbd_s12=True` when
    both `validation_passed` and `validated_on_xbd_s12` are explicitly True and
    valid loc/dmg checkpoint references are provided.
    """
    path = Path(manifest_path)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or not payload.get("model_id"):
        return None

    loc_ckpts = tuple(str(x) for x in payload.get("loc_checkpoints", []) if x and x != "unassigned")
    dmg_ckpts = tuple(str(x) for x in payload.get("dmg_checkpoints", []) if x and x != "unassigned")
    passed = bool(payload.get("validation_passed", False)) and bool(
        payload.get("validated_on_xbd_s12", False)
    )
    has_checkpoints = bool(loc_ckpts and dmg_ckpts)
    is_valid = passed and has_checkpoints

    default_roles = {
        "paired": ("s1_pre", "s1_post", "s2_pre", "s2_post"),
        "optical_pair": ("s2_pre", "s2_post"),
        "sar_pair": ("s1_pre", "s1_post"),
    }.get(str(payload.get("sensor_mode", "")), ())

    return ModelSpec(
        model_id=str(payload["model_id"]).strip().lower(),
        aliases=tuple(str(a).strip().lower() for a in payload.get("aliases", []) if str(a).strip()),
        sensor_mode=str(payload.get("sensor_mode", "paired")),
        required_roles=tuple(payload.get("required_roles") or default_roles),
        requires_pre_post_pair=bool(payload.get("requires_pre_post_pair", True)),
        supports_validity_masks=bool(payload.get("supports_validity_masks", True)),
        validated_on_xbd_s12=is_valid,
        available=is_valid,
        notes=str(payload.get("notes") or "Loaded from model manifest."),
        architecture=str(payload.get("architecture", "unet")),
        loc_checkpoints=loc_ckpts,
        dmg_checkpoints=dmg_ckpts,
        normalization_stats=dict(payload.get("normalization_stats") or {}),
        manifest_path=str(path.resolve()),
    )


def load_registry_from_dir(registry_dir: str | Path | None) -> list[ModelSpec]:
    """Discover validated `model_manifest.json` files inside registry_dir."""
    if not registry_dir:
        return []
    root = Path(registry_dir)
    if not root.exists():
        return []

    manifest_files: list[Path] = []
    direct_manifest = root / "model_manifest.json"
    if direct_manifest.is_file():
        manifest_files.append(direct_manifest)
    for candidate in sorted(root.glob("*/model_manifest.json")):
        if candidate not in manifest_files:
            manifest_files.append(candidate)

    specs: list[ModelSpec] = []
    for manifest_file in manifest_files:
        spec = load_validated_model_manifest(manifest_file)
        if spec is not None:
            specs.append(spec)
    return specs


def _merged_registry(registry_dir: str | Path | None = None) -> list[ModelSpec]:
    dynamic = {spec.model_id: spec for spec in load_registry_from_dir(registry_dir)}
    merged: list[ModelSpec] = []
    for static_spec in MODEL_REGISTRY:
        if static_spec.model_id in dynamic:
            merged.append(dynamic.pop(static_spec.model_id))
        else:
            merged.append(static_spec)
    merged.extend(dynamic.values())
    return merged


def lookup_model_spec(
    model_name: str | None,
    *,
    registry_dir: str | Path | None = None,
) -> ModelSpec | None:
    """Return the matching ModelSpec by canonical ID or alias."""
    registry = _merged_registry(registry_dir)
    if model_name is None:
        return registry[0]
    normalized = str(model_name).strip().lower()
    for spec in registry:
        if normalized == spec.model_id or normalized in spec.aliases:
            return spec
    return None


def check_model_for_inputs(
    preferred_model: str | None,
    available_roles: set[str] | tuple[str, ...] | list[str],
    *,
    sensor_mode: str = "paired",
    registry_dir: str | Path | None = None,
    allow_unvalidated_sar_placeholder: bool = False,
) -> tuple[bool, str | None, ModelSpec | None]:
    """Validate whether a registered, benchmarked model exists for the active inputs."""
    spec = lookup_model_spec(preferred_model, registry_dir=registry_dir)
    if spec is None:
        return (
            False,
            f"Preferred model {preferred_model!r} is not supported by the registered inference interfaces.",
            None,
        )

    roles_set = set(available_roles)
    if preferred_model is None and sensor_mode in {"optical_pair", "sar_pair"}:
        # Select the unimodal spec matching the active sensor_mode so we report an accurate gap.
        target_id = "xbd-s12-s2" if sensor_mode == "optical_pair" else "xbd-s12-s1"
        spec = lookup_model_spec(target_id, registry_dir=registry_dir) or spec

    if not spec.available or not spec.validated_on_xbd_s12:
        if (
            allow_unvalidated_sar_placeholder
            and sensor_mode == "optical_pair"
            and roles_set == {"s2_pre", "s2_post"}
            and (preferred_model is None or spec.model_id in {"xbd-s12", "xbd-s12-s2"})
        ):
            paired_spec = lookup_model_spec("xbd-s12", registry_dir=registry_dir)
            if paired_spec is not None:
                return True, None, paired_spec
        return (
            False,
            (
                f"No validated single-sensor model is currently available for sensor_mode={sensor_mode!r} "
                f"(model={spec.model_id!r}). {spec.notes} "
                "Zero-filling missing sensor channels into the 4-input xBD-S12 checkpoints is intentionally blocked."
            ),
            spec,
        )

    if roles_set != set(spec.required_roles):
        if spec.model_id == "xbd-s12":
            if (
                allow_unvalidated_sar_placeholder
                and sensor_mode == "optical_pair"
                and roles_set == {"s2_pre", "s2_post"}
            ):
                return True, None, spec
            return False, "The xBD-S12 inference contract requires all four Sentinel inputs.", spec
        return (
            False,
            f"Model {spec.model_id!r} requires roles {list(spec.required_roles)}, got {sorted(roles_set)}.",
            spec,
        )

    return True, None, spec
