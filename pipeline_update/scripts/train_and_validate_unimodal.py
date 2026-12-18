"""End-to-end unimodal xBD-S12 training, held-out benchmark gating, and registry packaging."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

from scripts.benchmark_unimodal import (
    DEFAULT_THRESHOLDS,
    SENSOR_MODE_ROLES,
    evaluate_confusion_metrics,
    package_validated_checkpoints,
)
from src.constants import LOGS_PATH, XBD_S12_PATH

DEFAULT_EXPERIMENT_PAIR: dict[str, tuple[str, str]] = {
    "optical_pair": ("s2_only_loc", "s2_only_dmg"),
    "sar_pair": ("s1_only_loc", "s1_only_dmg"),
}


def verify_xbd_s12_dataset_present(dataset_root: Path = XBD_S12_PATH) -> None:
    """Ensure the xBD-S12 dataset root and metadata file exist before training."""
    meta_file = dataset_root / "xbd_s12_metadata.geojson"
    if not dataset_root.is_dir() or not meta_file.is_file():
        raise FileNotFoundError(
            f"xBD-S12 dataset not found at '{dataset_root}' (missing 'xbd_s12_metadata.geojson'). "
            "Follow DATASET.md and run setup_dataset.sh before executing real xBD-S12 training."
        )


def _load_experiment_cfg(experiment_name: str, overrides: list[str] | None = None):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from src.constants import HYDRA_CONFIG_PATH

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    override_list = [f"+experiment={experiment_name}", *(overrides or [])]
    with initialize_config_dir(version_base=None, config_dir=str(HYDRA_CONFIG_PATH)):
        return compose(config_name="base", overrides=override_list)


def _predict_split_masks(
    loc_trainer: Any,
    dmg_trainer: Any,
    split: str = "test",
) -> tuple[np.ndarray, np.ndarray, int]:
    import torch

    loc_trainer.model.eval()
    dmg_trainer.model.eval()
    dataloader = dmg_trainer.dataloaders[split]
    truth_chunks: list[np.ndarray] = []
    pred_chunks: list[np.ndarray] = []
    num_samples = 0

    with torch.no_grad():
        for batch in dataloader:
            labels = batch["labels"].cpu().numpy()
            logits_loc = loc_trainer.batch_to_logits(batch)
            logits_dmg = dmg_trainer.batch_to_logits(batch)
            preds_loc = (torch.sigmoid(logits_loc) > 0.5).long().squeeze(1)
            preds_dmg = torch.argmax(logits_dmg[:, 1:], dim=1) + 1
            preds_dmg[preds_loc == 0] = 0
            preds = preds_dmg.cpu().numpy()

            num_samples += labels.shape[0]
            truth_chunks.append(labels.ravel())
            pred_chunks.append(preds.ravel())

    if not truth_chunks:
        raise RuntimeError(f"Split '{split}' produced zero evaluation batches.")
    return np.concatenate(truth_chunks), np.concatenate(pred_chunks), num_samples


def run_train_and_validate(
    *,
    sensor_mode: str,
    model_id: str,
    registry_dir: str | Path,
    loc_experiment: str | None = None,
    dmg_experiment: str | None = None,
    dataset_root: Path = XBD_S12_PATH,
    logger_mode: str = "local",
    max_epochs: int | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
    thresholds: dict[str, float] | None = None,
) -> Path:
    """Train localization + damage models on xBD-S12, evaluate test split, and register if passed."""
    if sensor_mode not in {"optical_pair", "sar_pair"}:
        raise ValueError(f"Unimodal training requires sensor_mode 'optical_pair' or 'sar_pair'; got {sensor_mode!r}.")

    verify_xbd_s12_dataset_present(dataset_root)

    from src.training.main import get_trainer_from_hydra_cfg

    default_loc, default_dmg = DEFAULT_EXPERIMENT_PAIR[sensor_mode]
    loc_exp = loc_experiment or default_loc
    dmg_exp = dmg_experiment or default_dmg

    overrides = [f"logger={logger_mode}"]
    if max_epochs is not None:
        overrides.append(f"training.max_epochs={int(max_epochs)}")
    if batch_size is not None:
        overrides.append(f"training.batch_size={int(batch_size)}")
    if num_workers is not None:
        overrides.append(f"num_workers={int(num_workers)}")

    loc_cfg = _load_experiment_cfg(loc_exp, overrides)
    dmg_cfg = _load_experiment_cfg(dmg_exp, overrides)

    loc_trainer = get_trainer_from_hydra_cfg(loc_cfg)
    loc_trainer.train()
    loc_ckpt = Path(loc_trainer.find_ckpt_path("best"))
    loc_trainer.resume(str(loc_ckpt), load_optimizer=False)

    dmg_trainer = get_trainer_from_hydra_cfg(dmg_cfg)
    dmg_trainer.train()
    dmg_ckpt = Path(dmg_trainer.find_ckpt_path("best"))
    dmg_trainer.resume(str(dmg_ckpt), load_optimizer=False)

    truth_flat, pred_flat, num_samples = _predict_split_masks(loc_trainer, dmg_trainer, split="test")
    result = evaluate_confusion_metrics(
        truth_flat,
        pred_flat,
        thresholds=thresholds,
        num_samples=num_samples,
    )

    stats_path = dataset_root / "normalization_stats.json"
    norm_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else None
    out_dir = Path(registry_dir) / model_id
    return package_validated_checkpoints(
        output_dir=out_dir,
        model_id=model_id,
        sensor_mode=sensor_mode,
        architecture=str(dmg_cfg.model.name),
        loc_checkpoint_paths=[loc_ckpt],
        dmg_checkpoint_paths=[dmg_ckpt],
        benchmark_result=result,
        normalization_stats=norm_stats,
        aliases=["optical-only" if sensor_mode == "optical_pair" else "sar-only"],
        require_validation_pass=True,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train, validate, and register unimodal xBD-S12 checkpoints.")
    parser.add_argument("--sensor-mode", required=True, choices=("optical_pair", "sar_pair"))
    parser.add_argument("--model-id", default=None, help="Target model ID (defaults to xbd-s12-s2 / xbd-s12-s1).")
    parser.add_argument("--registry-dir", default=str(LOGS_PATH / "model_registry"))
    parser.add_argument("--loc-experiment", default=None)
    parser.add_argument("--dmg-experiment", default=None)
    parser.add_argument("--dataset-root", default=str(XBD_S12_PATH))
    parser.add_argument("--logger", default="local", choices=("local", "wandb"))
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--min-f1-loc", type=float, default=DEFAULT_THRESHOLDS["min_f1_loc"])
    parser.add_argument("--min-f1-dmg", type=float, default=DEFAULT_THRESHOLDS["min_f1_dmg"])
    parser.add_argument("--min-f1-final", type=float, default=DEFAULT_THRESHOLDS["min_f1_final"])
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    model_id = args.model_id or ("xbd-s12-s2" if args.sensor_mode == "optical_pair" else "xbd-s12-s1")
    thresholds = {
        "min_f1_loc": args.min_f1_loc,
        "min_f1_dmg": args.min_f1_dmg,
        "min_f1_final": args.min_f1_final,
    }
    try:
        manifest_path = run_train_and_validate(
            sensor_mode=args.sensor_mode,
            model_id=model_id,
            registry_dir=args.registry_dir,
            loc_experiment=args.loc_experiment,
            dmg_experiment=args.dmg_experiment,
            dataset_root=Path(args.dataset_root),
            logger_mode=args.logger,
            max_epochs=args.max_epochs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            thresholds=thresholds,
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Validated unimodal model registered at: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
