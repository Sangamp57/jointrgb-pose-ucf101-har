"""Versioned checkpoint format shared by training, evaluation and inference."""

from __future__ import annotations

import inspect
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from models.classifier import HARModel
from utils.helpers import load_json, save_json, utc_now_iso

CHECKPOINT_FORMAT_VERSION = 1
REQUIRED_KEYS = {"format_version", "model", "data", "model_state"}


class CheckpointError(RuntimeError):
    """Raised when a checkpoint is missing, corrupt or incompatible."""


def _torch_load(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise CheckpointError(f"Checkpoint not found: {path}")
    kwargs: dict[str, Any] = {"map_location": map_location}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = True
    try:
        payload = torch.load(path, **kwargs)
    except Exception as exc:
        raise CheckpointError(
            f"Could not load checkpoint {path}. It may be corrupt or from an incompatible "
            f"PyTorch version. Original error: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise CheckpointError(f"Checkpoint {path} does not contain a dictionary payload.")
    missing = REQUIRED_KEYS - set(payload)
    if missing:
        raise CheckpointError(f"Checkpoint {path} is missing required keys: {sorted(missing)}")
    if int(payload.get("format_version", -1)) != CHECKPOINT_FORMAT_VERSION:
        raise CheckpointError(
            f"Unsupported checkpoint format {payload.get('format_version')!r} in {path}; "
            f"expected {CHECKPOINT_FORMAT_VERSION}."
        )
    return payload


def save_checkpoint(
    path: str | Path,
    *,
    model: HARModel,
    config: Mapping[str, Any],
    class_names: Sequence[str],
    num_frames: int,
    image_size: int,
    epoch: int,
    metrics: Mapping[str, Any] | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    scaler: Any | None = None,
    history: Sequence[Mapping[str, Any]] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save model, optimizer state and a JSON metadata sidecar."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model_config = model.config()
    metadata = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "created_at": utc_now_iso(),
        "model": model_config,
        "data": {
            "num_frames": int(num_frames),
            "image_size": int(image_size),
            "num_classes": len(class_names),
            "class_names": list(class_names),
            "num_keypoints": int(model.num_keypoints),
            "pose_input_dim": int(model.pose_input_dim),
            "rgb_normalization": "imagenet",
            "pose_layout": "T,17,3",
        },
        "epoch": int(epoch),
        "metrics": dict(metrics or {}),
        "config": dict(config),
        "extra": dict(extra or {}),
    }
    payload: dict[str, Any] = {
        **metadata,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "history": list(history or []),
    }
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        torch.save(payload, tmp_name)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
    save_json(path.with_suffix(path.suffix + ".json"), metadata)
    return path


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
    *,
    expected_classes: Sequence[str] | None = None,
    expected_num_frames: int | None = None,
    expected_image_size: int | None = None,
) -> dict[str, Any]:
    payload = _torch_load(path, map_location=map_location)
    validate_checkpoint(
        payload,
        expected_classes=expected_classes,
        expected_num_frames=expected_num_frames,
        expected_image_size=expected_image_size,
    )
    return payload


def validate_checkpoint(
    payload: Mapping[str, Any],
    *,
    expected_classes: Sequence[str] | None = None,
    expected_num_frames: int | None = None,
    expected_image_size: int | None = None,
) -> None:
    data = payload.get("data")
    if not isinstance(data, Mapping):
        raise CheckpointError("Checkpoint has no data metadata.")
    classes = data.get("class_names")
    if not isinstance(classes, list) or not classes:
        raise CheckpointError("Checkpoint is missing class names.")
    if int(data.get("num_classes", len(classes))) != len(classes):
        raise CheckpointError("Checkpoint class count does not match class_names.")
    if expected_classes is not None and list(expected_classes) != list(classes):
        raise CheckpointError(
            "Checkpoint class list is incompatible with the requested dataset. "
            "Use a checkpoint trained on exactly the same classes and class order."
        )
    if expected_num_frames is not None and int(data.get("num_frames", -1)) != int(expected_num_frames):
        raise CheckpointError(
            f"Checkpoint expects {data.get('num_frames')} frames, but {expected_num_frames} were requested."
        )
    if expected_image_size is not None and int(data.get("image_size", -1)) != int(expected_image_size):
        raise CheckpointError(
            f"Checkpoint expects image_size={data.get('image_size')}px, "
            f"but image_size={expected_image_size} was requested."
        )
    model_cfg = payload.get("model")
    if not isinstance(model_cfg, Mapping) or "mode" not in model_cfg:
        raise CheckpointError("Checkpoint has no valid model configuration.")
    if model_cfg["mode"] not in {"rgb", "pose", "fusion"}:
        raise CheckpointError(f"Unsupported checkpoint model mode: {model_cfg['mode']!r}")
    if int(model_cfg.get("num_classes", -1)) != len(classes):
        raise CheckpointError("Checkpoint model num_classes does not match class names.")
    if int(data.get("num_keypoints", 17)) != 17:
        raise CheckpointError("Checkpoint pose input must contain 17 COCO keypoints.")
    if int(data.get("pose_input_dim", 3)) != 3:
        raise CheckpointError("Checkpoint pose input must have x, y and confidence (3 values per joint).")
    if int(model_cfg.get("num_keypoints", 17)) != 17:
        raise CheckpointError("Checkpoint model is not configured for 17 COCO keypoints.")


def build_model_from_checkpoint(
    payload: Mapping[str, Any],
    device: str | torch.device = "cpu",
    *,
    strict: bool = True,
) -> HARModel:
    model_cfg = dict(payload["model"])
    # Never trigger a network download while loading weights.
    model_cfg["rgb_pretrained"] = False
    try:
        model = HARModel(**model_cfg)
    except TypeError as exc:
        raise CheckpointError(f"Checkpoint model configuration is incompatible: {exc}") from exc
    try:
        model.load_state_dict(payload["model_state"], strict=strict)
    except RuntimeError as exc:
        raise CheckpointError(f"Checkpoint state dict is incompatible with the model: {exc}") from exc
    model.to(device)
    model.eval()
    return model


def load_model_and_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
    *,
    expected_classes: Sequence[str] | None = None,
    expected_num_frames: int | None = None,
    expected_image_size: int | None = None,
) -> tuple[HARModel, dict[str, Any]]:
    payload = load_checkpoint(
        path,
        map_location=device,
        expected_classes=expected_classes,
        expected_num_frames=expected_num_frames,
        expected_image_size=expected_image_size,
    )
    model = build_model_from_checkpoint(payload, device=device)
    return model, payload


def load_checkpoint_metadata(path: str | Path) -> dict[str, Any]:
    """Fast metadata lookup using the JSON sidecar when available."""
    path = Path(path)
    sidecar = path.with_suffix(path.suffix + ".json")
    try:
        sidecar_is_fresh = sidecar.exists() and sidecar.stat().st_mtime >= path.stat().st_mtime
    except OSError:
        sidecar_is_fresh = False
    if sidecar_is_fresh:
        try:
            metadata = load_json(sidecar)
            if isinstance(metadata, dict) and "model" in metadata and "data" in metadata:
                return metadata
        except (OSError, ValueError):
            pass
    payload = _torch_load(path)
    return {key: value for key, value in payload.items() if key not in {"model_state", "optimizer_state"}}


def is_checkpoint(path: str | Path) -> bool:
    try:
        payload = load_checkpoint_metadata(path)
        validate_checkpoint(payload)
        return True
    except (CheckpointError, OSError, ValueError):
        return False
