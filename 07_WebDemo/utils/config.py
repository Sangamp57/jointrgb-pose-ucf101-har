"""Configuration loading, validation and path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, MutableMapping

from .helpers import (
    PROJECT_ROOT,
    ConfigError,
    apply_dot_overrides,
    apply_environment_overrides,
    deep_merge,
    load_json,
    load_yaml,
    resolve_path,
    save_yaml,
)

DEFAULT_CONFIG: dict[str, Any] = {
    "project": {"name": "JointRGB-Pose", "version": "1.0.0", "seed": 42},
    "paths": {
        "ucf101_root": "../UCF-101",
        "data_root": "data",
        "splits_root": "data/splits",
        "processed_root": "data/processed",
        "checkpoints_root": "checkpoints",
        "outputs_root": "outputs",
        "runs_root": "outputs/runs",
        "evaluation_root": "outputs/evaluation",
        "exports_root": "exports",
        "logs_root": "outputs/logs",
        "database": "outputs/history.db",
        "classes_file": "config/classes.json",
        "temp_dir": "outputs/tmp",
    },
    "dataset": {
        "name": "UCF101",
        "num_classes": 101,
        "splits": [1, 2, 3],
        "val_ratio": 0.10,
        "val_strategy": "group",
        "official_splits_archive": "https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip",
        "split_files": {"train": "trainlist{split:02d}.txt", "test": "testlist{split:02d}.txt"},
    },
    "data": {
        "num_frames": 16,
        "image_size": 224,
        "jpeg_quality": 92,
        "subset_classes": [],
        "max_videos_per_class": None,
        "normalize_rgb": True,
        "pose_input_dim": 3,
        "num_keypoints": 17,
        "allow_missing_pose": True,
        "train_color_jitter": 0.15,
        "train_horizontal_flip": 0.5,
        "num_workers": 2,
    },
    "preprocessing": {"frame_format": "jpeg", "overwrite": False, "yolo_batch_size": 16, "progress": True},
    "pose": {
        "model": "yolov8n-pose.pt",
        "device": "auto",
        "conf": 0.25,
        "iou": 0.50,
        "select": "largest",
        "min_keypoint_confidence": 0.0,
        "normalize": True,
    },
    "model": {
        "rgb_backbone": "resnet18",
        "rgb_pretrained": True,
        "freeze_rgb_backbone": False,
        "rgb_feature_dim": 512,
        "rgb_dropout": 0.2,
        "pose_joint_hidden": 64,
        "pose_frame_dim": 256,
        "pose_dropout": 0.3,
        "pose_joint_encoder_type": "mlp",
        "temporal_hidden": 256,
        "temporal_layers": 2,
        "temporal_dropout": 0.3,
        "temporal_bidirectional": True,
        "temporal_pooling": "attention",
        "fusion_strategy": "attention",
        "fusion_dim": 512,
        "fusion_attention_heads": 4,
        "fusion_dropout": 0.4,
        "classifier_hidden": 256,
        "classifier_dropout": 0.4,
    },
    "training": {
        "batch_size": 4,
        "epochs": 20,
        "lr": 0.0001,
        "weight_decay": 0.0001,
        "label_smoothing": 0.1,
        "grad_clip": 1.0,
        "scheduler": "cosine",
        "scheduler_patience": 2,
        "scheduler_factor": 0.5,
        "min_lr": 0.000001,
        "amp": True,
        "early_stopping_patience": 5,
        "monitor": "val_macro_f1",
        "monitor_mode": "max",
        "num_workers": 2,
        "pin_memory": True,
        "persistent_workers": True,
        "drop_last": True,
        "log_interval": 10,
        "save_latest": True,
        "seed": 42,
        "deterministic": False,
    },
    "inference": {
        "device": "auto",
        "window_size": 16,
        "stride": 8,
        "top_k": 5,
        "confidence_threshold": 0.0,
        "max_analysis_frames": 900,
        "max_frame_width": 960,
        "max_windows": 30,
        "timeline_window_seconds": 2.0,
        "timeline_stride_seconds": 1.0,
        "annotation_conf": 0.25,
        "default_model": None,
        "output_dir": "outputs/inference",
    },
    "app": {
        "title": "JointRGB-Pose Human Activity Recognition System",
        "max_upload_mb": 300,
        "history_limit": 20,
        "theme": "dark",
    },
}

VALID_POOLING = {"attention", "mean", "max"}
VALID_FUSION = {"concat", "attention"}
VALID_SCHEDULERS = {"cosine", "plateau", "none"}
VALID_BACKBONES = {"resnet18", "resnet50"}
VALID_VAL_STRATEGIES = {"group", "video"}


def _config_path(path: str | Path | None) -> Path:
    if path is None:
        return PROJECT_ROOT / "config" / "config.yaml"
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate


def load_config(
    config_path: str | Path | None = None,
    overrides: list[str] | None = None,
    use_env: bool = True,
) -> dict[str, Any]:
    """Load and validate the configuration.

    The packaged config is used as the base, then a custom file is deep-merged,
    then environment overrides, then ``KEY=VALUE`` command-line overrides.
    """
    config = deep_merge({}, DEFAULT_CONFIG)
    package_config = PROJECT_ROOT / "config" / "config.yaml"
    if package_config.exists():
        config = deep_merge(config, load_yaml(package_config))
    selected = _config_path(config_path)
    if selected.exists() and selected.resolve() != package_config.resolve():
        config = deep_merge(config, load_yaml(selected))
    if use_env:
        apply_environment_overrides(config)
    apply_dot_overrides(config, overrides)
    validate_config(config)
    return config


def get_value(config: Mapping[str, Any], dotted: str, default: Any = None) -> Any:
    cursor: Any = config
    for part in dotted.split("."):
        if not isinstance(cursor, Mapping) or part not in cursor:
            return default
        cursor = cursor[part]
    return cursor


def path_for(config: Mapping[str, Any], dotted: str) -> Path:
    value = get_value(config, dotted)
    if value is None:
        raise ConfigError(f"Missing path configuration: {dotted}")
    resolved = resolve_path(str(value), PROJECT_ROOT)
    assert resolved is not None
    return resolved


def save_config_snapshot(config: Mapping[str, Any], path: str | Path) -> None:
    save_yaml(path, config)


def validate_config(config: MutableMapping[str, Any]) -> None:
    if not isinstance(config.get("paths"), MutableMapping):
        raise ConfigError("Missing 'paths' section.")
    num_frames = int(get_value(config, "data.num_frames", 0))
    image_size = int(get_value(config, "data.image_size", 0))
    num_classes = int(get_value(config, "dataset.num_classes", 0))
    if num_frames < 1:
        raise ConfigError("data.num_frames must be >= 1.")
    if image_size < 32:
        raise ConfigError("data.image_size must be >= 32.")
    if num_classes < 1:
        raise ConfigError("dataset.num_classes must be >= 1.")
    splits = get_value(config, "dataset.splits", [])
    if not splits or any(int(s) not in {1, 2, 3} for s in splits):
        raise ConfigError("dataset.splits must be a non-empty subset of [1, 2, 3].")
    if get_value(config, "model.temporal_pooling") not in VALID_POOLING:
        raise ConfigError(f"model.temporal_pooling must be one of {sorted(VALID_POOLING)}.")
    if get_value(config, "model.fusion_strategy") not in VALID_FUSION:
        raise ConfigError(f"model.fusion_strategy must be one of {sorted(VALID_FUSION)}.")
    if get_value(config, "model.rgb_backbone") not in VALID_BACKBONES:
        raise ConfigError(f"model.rgb_backbone must be one of {sorted(VALID_BACKBONES)}.")
    if get_value(config, "training.scheduler") not in VALID_SCHEDULERS:
        raise ConfigError(f"training.scheduler must be one of {sorted(VALID_SCHEDULERS)}.")
    if get_value(config, "dataset.val_strategy") not in VALID_VAL_STRATEGIES:
        raise ConfigError(f"dataset.val_strategy must be one of {sorted(VALID_VAL_STRATEGIES)}.")
    ratio = float(get_value(config, "dataset.val_ratio", 0.0))
    if not 0 < ratio < 1:
        raise ConfigError("dataset.val_ratio must be in (0, 1).")
    monitor_mode = get_value(config, "training.monitor_mode")
    if monitor_mode not in {"max", "min"}:
        raise ConfigError("training.monitor_mode must be 'max' or 'min'.")
    batch_size = int(get_value(config, "training.batch_size", 0))
    if batch_size < 1:
        raise ConfigError("training.batch_size must be >= 1.")
    epochs = int(get_value(config, "training.epochs", 0))
    if epochs < 1:
        raise ConfigError("training.epochs must be >= 1.")
    monitor = str(get_value(config, "training.monitor", "val_macro_f1"))
    if monitor not in {"val_loss", "val_accuracy", "val_macro_f1"}:
        raise ConfigError("training.monitor must be val_loss, val_accuracy or val_macro_f1.")
    expected_mode = "min" if monitor == "val_loss" else "max"
    if monitor_mode != expected_mode:
        raise ConfigError(
            f"training.monitor_mode must be {expected_mode!r} when monitor is {monitor!r}."
        )
    if int(get_value(config, "inference.top_k", 5)) < 1:
        raise ConfigError("inference.top_k must be >= 1.")
    if int(get_value(config, "data.num_keypoints", 0)) != 17:
        raise ConfigError("This implementation expects 17 COCO keypoints.")


def load_class_names(config: Mapping[str, Any] | None = None) -> list[str]:
    """Load the canonical UCF101 class list (101 classes)."""
    if config is None:
        path = PROJECT_ROOT / "config" / "classes.json"
    else:
        path = path_for(config, "paths.classes_file")
    data = load_json(path)
    if isinstance(data, Mapping):
        classes = data.get("classes")
    else:
        classes = data
    if not isinstance(classes, list) or not all(isinstance(c, str) for c in classes):
        raise ConfigError(f"Invalid classes file: {path}")
    if len(set(classes)) != len(classes):
        raise ConfigError(f"Duplicate class names in {path}")
    expected = int(get_value(config or {}, "dataset.num_classes", len(classes)))
    if len(classes) != expected:
        raise ConfigError(f"Expected {expected} classes in {path}, found {len(classes)}.")
    return classes


def selected_class_names(config: Mapping[str, Any]) -> list[str]:
    """Return all classes or a validated configured subset (preserving class order)."""
    classes = load_class_names(config)
    subset = get_value(config, "data.subset_classes", []) or []
    if isinstance(subset, str):
        subset = [subset]
    if not subset:
        return classes
    unknown = sorted(set(subset) - set(classes))
    if unknown:
        raise ConfigError(f"Unknown classes in data.subset_classes: {unknown}")
    selected = [c for c in classes if c in set(subset)]
    if not selected:
        raise ConfigError("data.subset_classes is empty after validation.")
    return selected
