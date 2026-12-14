"""Shared training engine for RGB, pose and multimodal experiments."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from data.ucf101 import build_dataloader, load_split_metadata, read_manifest, resolve_cache_path
from models.classifier import HARModel, build_model
from utils.config import load_config, path_for, validate_config
from utils.database import init_database, upsert_experiment
from utils.device import cuda_peak_memory_mb, reset_cuda_peak_memory, resolve_device
from utils.helpers import (
    PROJECT_ROOT,
    ConfigError,
    apply_dot_overrides,
    ensure_dir,
    format_duration,
    save_json,
    save_yaml,
    seed_everything,
    utc_now_iso,
)
from utils.logger import setup_logger
from utils.metrics import compute_epoch_metrics

from .checkpoint import CheckpointError, load_checkpoint, save_checkpoint
from .experiment import (
    EXPERIMENTS,
    configure_experiment,
    experiment_paths,
    get_experiment,
)

MONITOR_KEYS = {"val_loss", "val_accuracy", "val_macro_f1"}


class TrainingError(RuntimeError):
    """Raised for invalid training prerequisites."""


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _check_manifest_caches(
    config: Mapping[str, Any],
    mode: str,
    manifests: Mapping[str, Path],
    logger: logging.Logger,
) -> dict[str, int]:
    missing_frames = 0
    missing_poses = 0
    total = 0
    for subset, path in manifests.items():
        rows = read_manifest(path)
        total += len(rows)
        for row in rows:
            if not resolve_cache_path(row["frame_cache"]).exists():
                missing_frames += 1
            if not resolve_cache_path(row["pose_cache"]).exists():
                missing_poses += 1
    if missing_frames:
        raise TrainingError(
            f"{missing_frames} frame caches are missing for train/validation. "
            "Run: python -m preprocessing.prepare_dataset --stage frames --split all"
        )
    if mode in {"pose", "fusion"} and missing_poses:
        allow = bool(config["data"].get("allow_missing_pose", True))
        message = (
            f"{missing_poses} pose caches are missing. Pose-zero fallback is enabled, but a "
            "pose-only/fusion result will be invalid if most poses are absent."
        )
        if mode == "pose" and not allow:
            raise TrainingError(
                message + " Run the pose preprocessing stage or set data.allow_missing_pose=true."
            )
        if missing_poses >= total:
            raise TrainingError(
                "All pose caches for train/validation are missing. Run the pose stage first."
            )
        logger.warning(message)
    return {"samples": total, "missing_frames": missing_frames, "missing_poses": missing_poses}


class HARTrainer:
    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        experiment_name: str,
        split: int,
        run_dir: str | Path,
        checkpoint_dir: str | Path,
        device_spec: str = "auto",
        resume_path: str | Path | None = None,
        limit_batches: int | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = dict(config)
        self.experiment = get_experiment(experiment_name)
        self.mode = self.experiment.mode
        self.experiment_name = experiment_name
        self.split = int(split)
        self.run_dir = ensure_dir(run_dir)
        self.checkpoint_dir = ensure_dir(checkpoint_dir)
        self.limit_batches = int(limit_batches) if limit_batches else None
        self.logger = logger or setup_logger(
            f"train.{experiment_name}.split_{split}", self.run_dir / "training.log"
        )

        self.seed = int(self.config["training"].get("seed", self.config["project"].get("seed", 42)))
        seed_everything(self.seed, deterministic=bool(self.config["training"].get("deterministic", False)))
        self.device = resolve_device(device_spec)
        self.class_names, self.metadata = self._load_split()
        self.num_classes = len(self.class_names)
        if self.num_classes < 2:
            raise TrainingError("At least two classes are required for classification training.")
        self.manifests = self._resolve_manifests()
        self.cache_health = _check_manifest_caches(
            self.config, self.mode, self.manifests, self.logger
        )

        self.train_dataset, self.train_loader = build_dataloader(
            self.config,
            self.manifests["train"],
            self.class_names,
            train=True,
            mode=self.mode,
            expected_split="train",
        )
        self.val_dataset, self.val_loader = build_dataloader(
            self.config,
            self.manifests["validation"],
            self.class_names,
            train=False,
            mode=self.mode,
            expected_split="validation",
        )
        if len(self.train_loader) == 0:
            raise TrainingError(
                "The training loader has zero batches. Increase the data subset or reduce batch size."
            )
        if len(self.val_loader) == 0:
            raise TrainingError(
                "The validation loader is empty. Recreate the split with a validation set "
                "(dataset.val_ratio and at least two training videos per class)."
            )

        self.model: HARModel = build_model(
            self.config, self.mode, num_classes=self.num_classes
        ).to(self.device)
        self.optimizer = AdamW(
            [parameter for parameter in self.model.parameters() if parameter.requires_grad],
            lr=float(self.config["training"]["lr"]),
            weight_decay=float(self.config["training"]["weight_decay"]),
        )
        self.scheduler_name = str(self.config["training"].get("scheduler", "cosine")).lower()
        self.monitor = str(self.config["training"].get("monitor", "val_macro_f1"))
        if self.monitor not in MONITOR_KEYS:
            raise TrainingError(f"training.monitor must be one of {sorted(MONITOR_KEYS)}.")
        self.monitor_mode = str(self.config["training"].get("monitor_mode", "max"))
        self.epochs = int(self.config["training"]["epochs"])
        self.scheduler = self._build_scheduler()
        self.use_amp = bool(self.config["training"].get("amp", True)) and self.device.type == "cuda"
        self.scaler = self._build_scaler()
        self.start_epoch = 1
        self.best_metric: float | None = None
        self.best_epoch = 0
        self.history: list[dict[str, Any]] = []
        self.best_checkpoint = self.checkpoint_dir / "best.pt"
        self.latest_checkpoint = self.checkpoint_dir / "latest.pt"
        self.database_path = path_for(self.config, "paths.database")
        self.status = "initialized"
        self.started_at = utc_now_iso()
        self.training_start = time.perf_counter()
        self.last_val_metrics: dict[str, float] = {}
        self._load_history_from_disk()
        if resume_path:
            self._resume(resume_path)
        self._write_config_snapshot()
        self._log_setup()

    def _load_split(self) -> tuple[list[str], dict[str, Any]]:
        metadata = load_split_metadata(self.config, self.split)
        classes = metadata.get("classes")
        if not isinstance(classes, list) or not classes:
            raise TrainingError("Split metadata is missing class names. Re-run preprocessing.")
        return list(classes), metadata

    def _resolve_manifests(self) -> dict[str, Path]:
        processed = self.metadata.get("processed_manifests", {})
        root = path_for(self.config, "paths.processed_root") / f"split_{self.split}"
        manifests = {}
        for subset in ("train", "validation"):
            value = processed.get(subset)
            path = Path(value) if value else root / f"{subset}.csv"
            if not path.is_absolute():
                path = PROJECT_ROOT / path
            if not path.exists():
                alt = root / f"{subset}.csv"
                if alt.exists():
                    path = alt
                else:
                    raise TrainingError(
                        f"Missing {subset} manifest: {path}. Run preprocessing.prepare_dataset."
                    )
            manifests[subset] = path
        return manifests

    def _build_scheduler(self):
        training = self.config["training"]
        if self.scheduler_name == "cosine":
            return CosineAnnealingLR(
                self.optimizer,
                T_max=max(1, self.epochs),
                eta_min=float(training.get("min_lr", 1e-6)),
            )
        if self.scheduler_name == "plateau":
            return ReduceLROnPlateau(
                self.optimizer,
                mode=self.monitor_mode,
                factor=float(training.get("scheduler_factor", 0.5)),
                patience=int(training.get("scheduler_patience", 2)),
                min_lr=float(training.get("min_lr", 1e-6)),
            )
        return None

    def _build_scaler(self):
        if not self.use_amp:
            return None
        try:
            return torch.amp.GradScaler("cuda", enabled=True)
        except (TypeError, AttributeError):  # older PyTorch
            return torch.cuda.amp.GradScaler(enabled=True)

    def _log_setup(self) -> None:
        counts = self.metadata.get("counts", {})
        params = self.model.parameter_count()
        self.logger.info("=" * 78)
        self.logger.info("%s | split %d", self.experiment.title, self.split)
        self.logger.info("Device: %s | AMP: %s | classes: %d", self.device, self.use_amp, self.num_classes)
        self.logger.info("Samples: %s | cache health: %s", counts, self.cache_health)
        self.logger.info("Model parameters: total=%s trainable=%s", params["total"], params["trainable"])
        self.logger.info("Run directory: %s", self.run_dir)
        self.logger.info("=" * 78)

    def _write_config_snapshot(self) -> None:
        save_yaml(self.run_dir / "config_used.yaml", self.config)
        save_json(self.run_dir / "run_metadata.json", {
            "experiment": self.experiment_name,
            "mode": self.mode,
            "split": self.split,
            "classes": self.class_names,
            "num_classes": self.num_classes,
            "device": str(self.device),
            "seed": self.seed,
            "started_at": self.started_at,
            "manifests": {key: str(value) for key, value in self.manifests.items()},
            "cache_health": self.cache_health,
        })

    def _load_history_from_disk(self) -> None:
        path = self.run_dir / "training_history.json"
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    data = json.load(handle)
                if isinstance(data, list):
                    self.history = data
            except (OSError, json.JSONDecodeError):
                pass

    def _resume(self, path: str | Path) -> None:
        resume_path = Path(path)
        if str(path) == "latest":
            resume_path = self.latest_checkpoint
        if not resume_path.is_absolute():
            candidate = Path(path)
            if not candidate.exists():
                candidate = self.run_dir / candidate
            resume_path = candidate
        payload = load_checkpoint(
            resume_path,
            map_location=self.device,
            expected_classes=self.class_names,
            expected_num_frames=int(self.config["data"]["num_frames"]),
            expected_image_size=int(self.config["data"]["image_size"]),
        )
        current = self.model.config()
        checkpoint_model = dict(payload["model"])
        ignore = {"rgb_pretrained", "rgb_dropout", "pose_dropout", "temporal_dropout", "fusion_dropout", "classifier_dropout"}
        differences = {
            key: (checkpoint_model.get(key), current.get(key))
            for key in sorted(set(checkpoint_model) | set(current))
            if key not in ignore and checkpoint_model.get(key) != current.get(key)
        }
        if differences:
            raise CheckpointError(f"Checkpoint architecture differs from current config: {differences}")
        self.model.load_state_dict(payload["model_state"])
        if payload.get("optimizer_state"):
            self.optimizer.load_state_dict(payload["optimizer_state"])
        if self.scheduler is not None and payload.get("scheduler_state"):
            self.scheduler.load_state_dict(payload["scheduler_state"])
        if self.scaler is not None and payload.get("scaler_state"):
            self.scaler.load_state_dict(payload["scaler_state"])
        self.start_epoch = int(payload.get("epoch", 0)) + 1
        self.history = list(payload.get("history", self.history))
        extra = payload.get("extra", {}) or {}
        self.best_metric = extra.get("best_metric")
        self.best_epoch = int(extra.get("best_epoch", 0) or 0)
        if self.best_metric is None and self.history:
            values = [row.get(self.monitor) for row in self.history if row.get(self.monitor) is not None]
            if values:
                self.best_metric = float(max(values) if self.monitor_mode == "max" else min(values))
                self.best_epoch = int(
                    max(self.history, key=lambda row: row.get(self.monitor, -np.inf))["epoch"]
                    if self.monitor_mode == "max"
                    else min(self.history, key=lambda row: row.get(self.monitor, np.inf))["epoch"]
                )
        self.logger.info(
            "Resumed from %s at epoch %d (best %s=%s)",
            resume_path,
            self.start_epoch,
            self.monitor,
            self.best_metric,
        )

    def _autocast(self):
        return torch.autocast(device_type=self.device.type, enabled=self.use_amp)

    def _forward(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if self.mode in {"rgb", "fusion"}:
            kwargs["rgb"] = batch["rgb"].to(self.device, non_blocking=True)
        if self.mode in {"pose", "fusion"}:
            kwargs["pose"] = batch["pose"].to(self.device, non_blocking=True)
            kwargs["pose_mask"] = batch["pose_mask"].to(self.device, non_blocking=True)
        return self.model(**kwargs)

    def _train_epoch(self, epoch: int) -> tuple[float, dict[str, float], float, float | None]:
        self.model.train()
        reset_cuda_peak_memory()
        start = time.perf_counter()
        loss_sum = 0.0
        sample_count = 0
        labels_all: list[np.ndarray] = []
        preds_all: list[np.ndarray] = []
        log_interval = int(self.config["training"].get("log_interval", 10))
        total_batches = len(self.train_loader)
        if self.limit_batches:
            total_batches = min(total_batches, self.limit_batches)
        self.logger.info(
            "Epoch %d/%d started | training batches: %d",
            epoch,
            self.epochs,
            total_batches,
        )
        for batch_index, batch in enumerate(self.train_loader, start=1):
            labels = batch["label"].to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            with self._autocast():
                output = self._forward(batch)
                loss = nn.functional.cross_entropy(
                    output["logits"],
                    labels,
                    label_smoothing=float(self.config["training"].get("label_smoothing", 0.1)),
                )
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                clip = float(self.config["training"].get("grad_clip", 0.0) or 0.0)
                if clip > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                clip = float(self.config["training"].get("grad_clip", 0.0) or 0.0)
                if clip > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), clip)
                self.optimizer.step()

            batch_size = int(labels.shape[0])
            loss_sum += float(loss.detach().item()) * batch_size
            sample_count += batch_size
            labels_all.append(labels.detach().cpu().numpy())
            preds_all.append(output["logits"].detach().argmax(dim=1).cpu().numpy())
            if log_interval > 0 and (batch_index % log_interval == 0 or batch_index == total_batches):
                batch_elapsed = time.perf_counter() - start
                percent = 100.0 * batch_index / max(total_batches, 1)
                eta = batch_elapsed / max(batch_index, 1) * max(total_batches - batch_index, 0)
                self.logger.info(
                    "Epoch %d/%d | batch %d/%d (%.1f%%) | loss %.4f | lr %.2e | "
                    "elapsed %s | ETA %s",
                    epoch,
                    self.epochs,
                    batch_index,
                    total_batches,
                    percent,
                    loss_sum / max(sample_count, 1),
                    self.optimizer.param_groups[0]["lr"],
                    format_duration(batch_elapsed),
                    format_duration(eta),
                )
            if self.limit_batches and batch_index >= self.limit_batches:
                break
        _sync(self.device)
        elapsed = time.perf_counter() - start
        metrics = compute_epoch_metrics(
            np.concatenate(labels_all) if labels_all else np.array([]),
            np.concatenate(preds_all) if preds_all else np.array([]),
            self.num_classes,
        )
        peak = cuda_peak_memory_mb()
        return loss_sum / max(sample_count, 1), metrics, elapsed, peak

    @torch.no_grad()
    def _validate(self) -> tuple[float, dict[str, float], float, float | None]:
        self.model.eval()
        start = time.perf_counter()
        loss_sum = 0.0
        sample_count = 0
        labels_all: list[np.ndarray] = []
        preds_all: list[np.ndarray] = []
        total_batches = len(self.val_loader)
        self.logger.info("Validation started | batches: %d", total_batches)
        for batch in self.val_loader:
            labels = batch["label"].to(self.device, non_blocking=True)
            with self._autocast():
                output = self._forward(batch)
                loss = nn.functional.cross_entropy(
                    output["logits"],
                    labels,
                    label_smoothing=float(self.config["training"].get("label_smoothing", 0.1)),
                )
            batch_size = int(labels.shape[0])
            loss_sum += float(loss.item()) * batch_size
            sample_count += batch_size
            labels_all.append(labels.cpu().numpy())
            preds_all.append(output["logits"].argmax(dim=1).cpu().numpy())
        _sync(self.device)
        elapsed = time.perf_counter() - start
        self.logger.info("Validation completed in %s", format_duration(elapsed))
        metrics = compute_epoch_metrics(
            np.concatenate(labels_all) if labels_all else np.array([]),
            np.concatenate(preds_all) if preds_all else np.array([]),
            self.num_classes,
        )
        peak = cuda_peak_memory_mb()
        return loss_sum / max(sample_count, 1), metrics, elapsed, peak

    def _is_better(self, value: float) -> bool:
        if self.best_metric is None:
            return True
        if self.monitor_mode == "max":
            return value > self.best_metric
        return value < self.best_metric

    def _selected_value(self, row: Mapping[str, Any]) -> float:
        return float(row[self.monitor])

    def _write_history(self) -> None:
        save_json(self.run_dir / "training_history.json", self.history)
        fields = [
            "epoch",
            "train_loss",
            "train_accuracy",
            "train_macro_precision",
            "train_macro_recall",
            "train_macro_f1",
            "val_loss",
            "val_accuracy",
            "val_macro_precision",
            "val_macro_recall",
            "val_macro_f1",
            "val_weighted_f1",
            "lr",
            "epoch_seconds",
            "gpu_peak_mb",
            "train_samples_per_second",
            "val_samples_per_second",
        ]
        with open(self.run_dir / "training_history.csv", "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.history)

    def _save_checkpoint(self, epoch: int, is_best: bool) -> None:
        metrics = {
            "val_loss": float(self.last_val_metrics.get("val_loss", 0.0)),
            "val_accuracy": float(self.last_val_metrics.get("val_accuracy", 0.0)),
            "val_macro_precision": float(self.last_val_metrics.get("val_macro_precision", 0.0)),
            "val_macro_recall": float(self.last_val_metrics.get("val_macro_recall", 0.0)),
            "val_macro_f1": float(self.last_val_metrics.get("val_macro_f1", 0.0)),
            "val_weighted_f1": float(self.last_val_metrics.get("val_weighted_f1", 0.0)),
        }
        extra = {
            "experiment": self.experiment_name,
            "title": self.experiment.title,
            "mode": self.mode,
            "split": self.split,
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "selection_metric": self.monitor,
            "selection_mode": self.monitor_mode,
            "class_names": self.class_names,
            "run_dir": str(self.run_dir),
        }
        target = self.best_checkpoint if is_best else self.latest_checkpoint
        save_checkpoint(
            target,
            model=self.model,
            config=self.config,
            class_names=self.class_names,
            num_frames=int(self.config["data"]["num_frames"]),
            image_size=int(self.config["data"]["image_size"]),
            epoch=epoch,
            metrics=metrics,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            history=self.history,
            extra=extra,
        )
        if is_best:
            self.logger.info("Saved best checkpoint: %s", target)

    def _db_update(self, status: str) -> None:
        try:
            init_database(self.database_path)
            upsert_experiment(
                self.database_path,
                experiment=self.experiment_name,
                split=self.split,
                run_dir=str(self.run_dir),
                best_checkpoint=str(self.best_checkpoint) if self.best_checkpoint.exists() else None,
                best_epoch=self.best_epoch or None,
                best_metric=self.best_metric,
                metric_name=self.monitor,
                status=status,
                config=self.config,
                notes=self.experiment.description,
            )
        except Exception as exc:  # noqa: BLE001 - history logging must not stop training
            self.logger.warning("Could not update experiment database: %s", exc)

    def _save_summary(self, status: str, error: str | None = None) -> dict[str, Any]:
        elapsed = time.perf_counter() - self.training_start
        summary = {
            "experiment": self.experiment_name,
            "title": self.experiment.title,
            "mode": self.mode,
            "split": self.split,
            "status": status,
            "error": error,
            "started_at": self.started_at,
            "finished_at": utc_now_iso(),
            "total_time_s": elapsed,
            "total_time": format_duration(elapsed),
            "epochs_configured": self.epochs,
            "epochs_completed": len(self.history),
            "best_epoch": self.best_epoch or None,
            "best_metric": self.best_metric,
            "selection_metric": self.monitor,
            "best_checkpoint": str(self.best_checkpoint) if self.best_checkpoint.exists() else None,
            "latest_checkpoint": str(self.latest_checkpoint) if self.latest_checkpoint.exists() else None,
            "history_path": str(self.run_dir / "training_history.json"),
            "num_classes": self.num_classes,
            "classes": self.class_names,
            "device": str(self.device),
            "cache_health": self.cache_health,
        }
        save_json(self.run_dir / "summary.json", summary)
        return summary

    def fit(self) -> dict[str, Any]:
        self.status = "running"
        self._db_update("running")
        early_patience = int(self.config["training"].get("early_stopping_patience", 0) or 0)
        epochs_without_improvement = 0
        status = "completed"
        try:
            for epoch in range(self.start_epoch, self.epochs + 1):
                epoch_start = time.perf_counter()
                train_loss, train_metrics, train_time, train_peak = self._train_epoch(epoch)
                val_loss, val_metrics, val_time, val_peak = self._validate()
                self.last_val_metrics = {
                    "val_loss": val_loss,
                    "val_accuracy": val_metrics["accuracy"],
                    "val_macro_precision": val_metrics.get("macro_precision", 0.0),
                    "val_macro_recall": val_metrics.get("macro_recall", 0.0),
                    "val_macro_f1": val_metrics["macro_f1"],
                    "val_weighted_f1": val_metrics.get("weighted_f1", 0.0),
                }
                row = {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_accuracy": train_metrics["accuracy"],
                    "train_macro_precision": train_metrics.get("macro_precision", 0.0),
                    "train_macro_recall": train_metrics.get("macro_recall", 0.0),
                    "train_macro_f1": train_metrics["macro_f1"],
                    "val_loss": val_loss,
                    "val_accuracy": val_metrics["accuracy"],
                    "val_macro_precision": val_metrics.get("macro_precision", 0.0),
                    "val_macro_recall": val_metrics.get("macro_recall", 0.0),
                    "val_macro_f1": val_metrics["macro_f1"],
                    "val_weighted_f1": val_metrics.get("weighted_f1", 0.0),
                    "lr": float(self.optimizer.param_groups[0]["lr"]),
                    "epoch_seconds": time.perf_counter() - epoch_start,
                    "gpu_peak_mb": max(filter(None, [train_peak, val_peak]), default=None),
                    "train_samples_per_second": len(self.train_dataset) / max(train_time, 1e-9),
                    "val_samples_per_second": len(self.val_dataset) / max(val_time, 1e-9),
                    "train_time_s": train_time,
                    "val_time_s": val_time,
                }
                self.history.append(row)
                monitor_value = self._selected_value(row)
                improved = self._is_better(monitor_value)
                if improved:
                    self.best_metric = monitor_value
                    self.best_epoch = epoch
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1

                if self.scheduler_name == "cosine" and self.scheduler is not None:
                    self.scheduler.step()
                elif self.scheduler_name == "plateau" and self.scheduler is not None:
                    self.scheduler.step(monitor_value)

                self._write_history()
                if improved:
                    self._save_checkpoint(epoch, True)
                if self.config["training"].get("save_latest", True):
                    self._save_checkpoint(epoch, False)
                self._db_update("running")
                session_epochs = max(epoch - self.start_epoch + 1, 1)
                elapsed_total = time.perf_counter() - self.training_start
                avg_epoch_s = elapsed_total / session_epochs
                remaining_s = avg_epoch_s * max(self.epochs - epoch, 0)
                self.logger.info(
                    "Epoch %d/%d completed in %s | train loss %.4f acc %.4f macroF1 %.4f | "
                    "val loss %.4f acc %.4f macroP %.4f macroR %.4f macroF1 %.4f | "
                    "progress %d/%d | avg epoch %s | estimated remaining %s",
                    epoch,
                    self.epochs,
                    format_duration(row["epoch_seconds"]),
                    train_loss,
                    train_metrics["accuracy"],
                    train_metrics.get("macro_f1", 0.0),
                    val_loss,
                    val_metrics["accuracy"],
                    val_metrics.get("macro_precision", 0.0),
                    val_metrics.get("macro_recall", 0.0),
                    val_metrics["macro_f1"],
                    epoch,
                    self.epochs,
                    format_duration(avg_epoch_s),
                    format_duration(remaining_s),
                )
                if early_patience > 0 and epochs_without_improvement >= early_patience:
                    status = "early_stopped"
                    self.logger.info(
                        "Early stopping after %d epochs without improvement.",
                        epochs_without_improvement,
                    )
                    break
        except KeyboardInterrupt:
            self.status = "interrupted"
            self._write_history()
            summary = self._save_summary("interrupted")
            self._db_update("interrupted")
            self.logger.warning("Training interrupted. Latest checkpoint is resumable.")
            raise
        except Exception as exc:
            self.status = "failed"
            summary = self._save_summary("failed", error=str(exc))
            self._db_update("failed")
            self.logger.exception("Training failed: %s", exc)
            raise
        self.status = status
        self._write_history()
        # Ensure latest always exists and matches the final state.
        self._save_checkpoint(self.history[-1]["epoch"] if self.history else 0, False)
        summary = self._save_summary(status)
        self._db_update("completed" if status == "completed" else status)
        self.logger.info(
            "Training %s. Best epoch=%s %s=%s. Summary: %s",
            status,
            self.best_epoch,
            self.monitor,
            self.best_metric,
            self.run_dir / "summary.json",
        )
        return summary


def build_arg_parser(description: str, default_experiment: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--experiment", default=default_experiment, choices=sorted(EXPERIMENTS))
    parser.add_argument("--split", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", default=None, help="auto, cpu, cuda, cuda:0, mps")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--resume", nargs="?", const="latest", default=None,
                        help="Resume from latest.pt (no path) or a checkpoint path.")
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--overwrite", action="store_true", help="Delete an existing run directory first.")
    parser.add_argument("--limit-batches", type=int, default=None, help="Debug/smoke-test only.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        help="Dot override, e.g. --set training.epochs=2")
    return parser


def run_training(mode: str, args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config, overrides=None)
    spec = get_experiment(args.experiment)
    if spec.mode != mode:
        raise ConfigError(
            f"Experiment {args.experiment!r} uses mode {spec.mode!r}, but this script is for {mode!r}."
        )
    config = configure_experiment(config, args.experiment)
    apply_dot_overrides(config, getattr(args, "overrides", []) or [])
    if args.epochs is not None:
        config["training"]["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        config["training"]["batch_size"] = int(args.batch_size)
    if args.lr is not None:
        config["training"]["lr"] = float(args.lr)
    if args.num_workers is not None:
        config["training"]["num_workers"] = int(args.num_workers)
    if args.seed is not None:
        config["training"]["seed"] = int(args.seed)
    if args.device is not None:
        config["inference"]["device"] = args.device
    validate_config(config)
    paths = experiment_paths(config, args.experiment, args.split)
    run_dir = Path(args.run_dir) if args.run_dir else paths["run_dir"]
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else paths["checkpoint_dir"]
    if not run_dir.is_absolute():
        run_dir = Path(__file__).resolve().parents[1] / run_dir
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = Path(__file__).resolve().parents[1] / checkpoint_dir
    if args.overwrite and args.resume:
        raise ConfigError("--overwrite and --resume are mutually exclusive.")
    if run_dir.exists() and any(run_dir.iterdir()):
        if args.overwrite:
            shutil.rmtree(run_dir)
            if checkpoint_dir.exists():
                for artifact in checkpoint_dir.glob("best.pt*"):
                    artifact.unlink(missing_ok=True)
                for artifact in checkpoint_dir.glob("latest.pt*"):
                    artifact.unlink(missing_ok=True)
        elif not args.resume:
            raise ConfigError(
                f"Run directory already exists: {run_dir}. Use --resume to continue, "
                "--overwrite to replace it, or --run-dir to choose another directory."
            )
    ensure_dir(run_dir)
    logger = setup_logger(
        f"train.{args.experiment}.split_{args.split}", run_dir / "training.log"
    )
    trainer = HARTrainer(
        config,
        experiment_name=args.experiment,
        split=args.split,
        run_dir=run_dir,
        checkpoint_dir=checkpoint_dir,
        device_spec=str(config["inference"].get("device", "auto")),
        resume_path=args.resume,
        limit_batches=args.limit_batches,
        logger=logger,
    )
    return trainer.fit()
