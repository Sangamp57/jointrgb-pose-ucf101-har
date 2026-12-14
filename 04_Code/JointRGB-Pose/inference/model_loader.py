"""Checkpoint discovery, validation and model loading for inference."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import torch

from models.classifier import HARModel
from training.checkpoint import (
    CheckpointError,
    build_model_from_checkpoint,
    load_checkpoint,
    load_checkpoint_metadata,
    validate_checkpoint,
)
from utils.config import path_for
from utils.device import resolve_device

LOGGER = logging.getLogger(__name__)


class ModelLoaderError(RuntimeError):
    """Raised when no compatible checkpoint can be loaded."""


@dataclass
class CheckpointInfo:
    path: Path
    experiment: str
    title: str
    mode: str
    split: int | None
    num_classes: int
    num_frames: int
    image_size: int
    epoch: int
    best_metric: float | None
    selection_metric: str | None
    created_at: str | None
    class_names: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    size_bytes: int = 0

    @property
    def display_name(self) -> str:
        split = f"split {self.split}" if self.split else "split n/a"
        metric = (
            f"{self.selection_metric}={self.best_metric:.4f}"
            if self.best_metric is not None and self.selection_metric
            else "no metric"
        )
        return (
            f"{self.experiment} | {split} | {self.mode} | {self.path.stem} "
            f"| ep {self.epoch} | {metric}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "experiment": self.experiment,
            "title": self.title,
            "mode": self.mode,
            "split": self.split,
            "num_classes": self.num_classes,
            "num_frames": self.num_frames,
            "image_size": self.image_size,
            "epoch": self.epoch,
            "best_metric": self.best_metric,
            "selection_metric": self.selection_metric,
            "created_at": self.created_at,
            "metrics": self.metrics,
            "size_bytes": self.size_bytes,
        }


@dataclass
class ModelBundle:
    info: CheckpointInfo
    model: HARModel
    payload: dict[str, Any]
    class_names: list[str]
    device: torch.device
    num_frames: int
    image_size: int
    mode: str

    @property
    def display_name(self) -> str:
        return self.info.display_name

    def to_dict(self) -> dict[str, Any]:
        return {
            "info": self.info.to_dict(),
            "device": str(self.device),
            "num_frames": self.num_frames,
            "image_size": self.image_size,
            "mode": self.mode,
            "num_classes": len(self.class_names),
        }


def _info_from_metadata(path: Path, metadata: Mapping[str, Any]) -> CheckpointInfo:
    validate_checkpoint(metadata)
    model = metadata.get("model", {})
    data = metadata.get("data", {})
    extra = metadata.get("extra", {}) or {}
    experiment = str(extra.get("experiment") or path.parent.parent.name)
    return CheckpointInfo(
        path=path,
        experiment=experiment,
        title=str(extra.get("title", experiment)),
        mode=str(model.get("mode", "unknown")),
        split=int(extra["split"]) if extra.get("split") is not None else None,
        num_classes=int(data.get("num_classes", len(data.get("class_names", [])))),
        num_frames=int(data.get("num_frames", 16)),
        image_size=int(data.get("image_size", 224)),
        epoch=int(metadata.get("epoch", 0)),
        best_metric=(
            float(extra["best_metric"]) if extra.get("best_metric") is not None else None
        ),
        selection_metric=extra.get("selection_metric"),
        created_at=metadata.get("created_at"),
        class_names=list(data.get("class_names", [])),
        metrics=dict(metadata.get("metrics", {}) or {}),
        size_bytes=path.stat().st_size,
    )


def inspect_checkpoint(path: str | Path) -> CheckpointInfo:
    path = Path(path)
    if not path.exists():
        raise ModelLoaderError(f"Checkpoint not found: {path}")
    try:
        metadata = load_checkpoint_metadata(path)
        return _info_from_metadata(path, metadata)
    except (CheckpointError, OSError, ValueError) as exc:
        raise ModelLoaderError(f"Invalid checkpoint {path}: {exc}") from exc


def _checkpoint_paths(root: Path) -> list[Path]:
    if not root.exists():
        return []
    paths = []
    for pattern in ("*.pt", "*.pth"):
        paths.extend(root.rglob(pattern))
    return sorted({path.resolve() for path in paths if path.is_file()})


def discover_checkpoints(
    config: Mapping[str, Any],
    *,
    include_exports: bool = False,
) -> list[CheckpointInfo]:
    roots = [path_for(config, "paths.checkpoints_root")]
    if include_exports:
        roots.append(path_for(config, "paths.exports_root"))
    infos: list[CheckpointInfo] = []
    seen: set[Path] = set()
    for root in roots:
        for path in _checkpoint_paths(root):
            if path in seen:
                continue
            seen.add(path)
            try:
                infos.append(inspect_checkpoint(path))
            except ModelLoaderError as exc:
                LOGGER.warning("%s", exc)
    infos.sort(key=lambda info: (info.created_at or "", str(info.path)), reverse=True)
    # Prefer best checkpoints in the selector while keeping newest experiments first.
    infos.sort(key=lambda info: info.path.name != "best.pt")
    return infos


class ModelRegistry:
    """Discover checkpoints without loading model weights."""

    def __init__(self, config: Mapping[str, Any], *, include_exports: bool = False) -> None:
        self.config = config
        self.include_exports = include_exports
        self._infos: list[CheckpointInfo] = []
        self.refresh()

    def refresh(self) -> None:
        self._infos = discover_checkpoints(self.config, include_exports=self.include_exports)

    @property
    def entries(self) -> list[CheckpointInfo]:
        return list(self._infos)

    def get(self, path: str | Path) -> CheckpointInfo | None:
        target = Path(path).resolve()
        for info in self._infos:
            if info.path.resolve() == target:
                return info
        return None

    def default(self) -> CheckpointInfo | None:
        configured = self.config.get("inference", {}).get("default_model")
        if configured:
            try:
                return inspect_checkpoint(configured)
            except ModelLoaderError:
                pass
        return self._infos[0] if self._infos else None


def load_bundle(
    checkpoint_path: str | Path,
    config: Mapping[str, Any],
    *,
    device_spec: str | None = None,
    expected_num_frames: int | None = None,
    expected_image_size: int | None = None,
) -> ModelBundle:
    path = Path(checkpoint_path)
    if not path.exists():
        raise ModelLoaderError(f"Checkpoint not found: {path}")
    device = resolve_device(device_spec or str(config.get("inference", {}).get("device", "auto")))
    try:
        payload = load_checkpoint(
            path,
            map_location=device,
            expected_num_frames=expected_num_frames,
            expected_image_size=expected_image_size,
        )
        info = _info_from_metadata(path, payload)
        model = build_model_from_checkpoint(payload, device=device)
    except CheckpointError as exc:
        raise ModelLoaderError(f"Could not load checkpoint {path}: {exc}") from exc
    except RuntimeError as exc:
        raise ModelLoaderError(f"Could not initialize the model on {device}: {exc}") from exc
    class_names = list(payload["data"]["class_names"])
    if len(class_names) != int(model.num_classes):
        raise ModelLoaderError("Checkpoint class list and classifier output size do not match.")
    num_frames = int(payload["data"]["num_frames"])
    image_size = int(payload["data"]["image_size"])
    mode = str(payload["model"]["mode"])
    LOGGER.info(
        "Loaded %s | mode=%s classes=%d frames=%d size=%d device=%s",
        path,
        mode,
        len(class_names),
        num_frames,
        image_size,
        device,
    )
    return ModelBundle(
        info=info,
        model=model,
        payload=payload,
        class_names=class_names,
        device=device,
        num_frames=num_frames,
        image_size=image_size,
        mode=mode,
    )
