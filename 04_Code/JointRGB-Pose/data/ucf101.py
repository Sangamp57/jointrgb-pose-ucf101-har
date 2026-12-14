"""PyTorch dataset backed by the resumable frame/pose cache."""

from __future__ import annotations

import csv
import json
import logging
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from preprocessing.feature_cache import load_frames_cache, load_pose_cache
from utils.helpers import PROJECT_ROOT

LOGGER = logging.getLogger(__name__)
IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
COCO_FLIP_PAIRS = [
    (1, 2),
    (3, 4),
    (5, 6),
    (7, 8),
    (9, 10),
    (11, 12),
    (13, 14),
    (15, 16),
]


class DatasetError(RuntimeError):
    """Raised when a cached feature is missing or a manifest is invalid."""


def _resolve_cache_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def resolve_cache_path(value: str | Path) -> Path:
    """Resolve a cache path stored in a manifest."""
    return _resolve_cache_path(value)


def load_split_metadata(
    config: Mapping[str, Any],
    split: int,
    *,
    processed: bool = True,
) -> dict[str, Any]:
    from utils.config import path_for

    if processed:
        path = path_for(config, "paths.processed_root") / f"split_{int(split)}" / "dataset.json"
    else:
        path = path_for(config, "paths.splits_root") / f"split_{int(split)}" / "split.json"
    if not path.exists():
        raise DatasetError(
            f"Split metadata not found: {path}. Run preprocessing.prepare_dataset first."
        )
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise DatasetError(f"Manifest not found: {path}")
    with open(path, "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise DatasetError(f"Manifest is empty: {path}")
    required = {"video_id", "class_name", "label", "frame_cache", "pose_cache"}
    missing = required - set(rows[0])
    if missing:
        raise DatasetError(f"Manifest {path} is missing columns: {sorted(missing)}")
    return rows


def _resample_indices(length: int, target: int) -> np.ndarray:
    if length <= 0:
        raise DatasetError("Cannot resample an empty sequence.")
    if target <= 0:
        raise DatasetError("num_frames must be positive.")
    return np.clip(
        np.rint(np.linspace(0, length - 1, num=target)).astype(np.int64), 0, length - 1
    )


def _flip_pose_horizontally(pose: np.ndarray) -> np.ndarray:
    flipped = pose.copy()
    valid = pose[..., 2] > 0
    flipped[..., 0] = np.where(valid, 1.0 - pose[..., 0], 0.0)
    for left, right in COCO_FLIP_PAIRS:
        flipped[:, [left, right], :] = flipped[:, [right, left], :]
    return flipped


def _color_jitter(frames: np.ndarray, amount: float, rng: Any) -> np.ndarray:
    if amount <= 0:
        return frames
    factor = 1.0 + float(rng.uniform(-amount, amount))
    bias = float(rng.uniform(-amount, amount)) * 0.25
    return np.clip(frames * factor + bias, 0.0, 1.0).astype(np.float32)


class CachedUCF101Dataset(Dataset):
    """Load clips from JPEG frame caches and pose caches.

    Each item returns:
        rgb: ``[T, 3, H, W]`` float32 ImageNet-normalized
        pose: ``[T, 17, 3]`` float32 (x, y normalized; confidence)
        pose_mask: ``[T]`` bool, True when at least one keypoint was detected
        label: int
        video_id: str
    """

    def __init__(
        self,
        config: Mapping[str, Any],
        manifest_path: str | Path,
        class_names: Sequence[str],
        *,
        train: bool = False,
        num_frames: int | None = None,
        image_size: int | None = None,
        load_pose: bool = True,
        require_pose: bool = False,
        normalize_rgb: bool | None = None,
        expected_split: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.manifest_path = Path(manifest_path)
        self.rows = read_manifest(self.manifest_path)
        self.class_names = list(class_names)
        self.num_frames = int(num_frames if num_frames is not None else config["data"]["num_frames"])
        self.image_size = int(image_size if image_size is not None else config["data"]["image_size"])
        self.train = bool(train)
        self.load_pose = bool(load_pose)
        self.require_pose = bool(require_pose)
        self.allow_missing_pose = bool(config["data"].get("allow_missing_pose", True))
        self.normalize_rgb = (
            bool(config["data"].get("normalize_rgb", True)) if normalize_rgb is None else bool(normalize_rgb)
        )
        self.flip_probability = float(config["data"].get("train_horizontal_flip", 0.5)) if train else 0.0
        self.color_jitter = float(config["data"].get("train_color_jitter", 0.15)) if train else 0.0
        self.expected_split = expected_split
        self._validate()

    def _validate(self) -> None:
        if not self.class_names:
            raise DatasetError("class_names is empty.")
        seen = set()
        for row in self.rows:
            video_id = row["video_id"]
            if video_id in seen:
                raise DatasetError(f"Duplicate video {video_id} in {self.manifest_path}")
            seen.add(video_id)
            label = int(row["label"])
            if label < 0 or label >= len(self.class_names):
                raise DatasetError(f"Invalid label {label} for {video_id}.")
            if row["class_name"] != self.class_names[label]:
                raise DatasetError(
                    f"Label/class mismatch for {video_id}: {row['class_name']} vs "
                    f"{self.class_names[label]}."
                )
            if self.expected_split is not None and row.get("split") not in (None, "", self.expected_split):
                raise DatasetError(
                    f"Manifest {self.manifest_path} contains split={row.get('split')}, "
                    f"expected {self.expected_split}. Refusing possible test leakage."
                )

    def __len__(self) -> int:
        return len(self.rows)

    def _resample_frames(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        if len(frames) == self.num_frames:
            return frames
        indices = _resample_indices(len(frames), self.num_frames)
        return [frames[int(i)] for i in indices]

    def _prepare_rgb(
        self,
        frames: list[np.ndarray],
        rng: Any,
        flip: bool,
    ) -> np.ndarray:
        resampled = self._resample_frames(frames)
        processed = []
        for frame in resampled:
            if frame.shape[0] != self.image_size or frame.shape[1] != self.image_size:
                frame = cv2.resize(
                    frame, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR
                )
            processed.append(frame.astype(np.float32) / 255.0)
        array = np.stack(processed, axis=0)  # [T, H, W, 3]
        if flip:
            array = np.flip(array, axis=2).copy()
        if self.train and self.color_jitter > 0:
            array = _color_jitter(array, self.color_jitter, rng)
        array = np.transpose(array, (0, 3, 1, 2))  # [T, C, H, W]
        if self.normalize_rgb:
            array = (array - IMAGENET_MEAN) / IMAGENET_STD
        return array.astype(np.float32)

    def _prepare_pose(
        self,
        pose: np.ndarray | None,
        flip: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        if pose is None:
            return np.zeros((self.num_frames, 17, 3), np.float32), np.zeros(self.num_frames, bool)
        if pose.shape[0] == self.num_frames:
            resampled = pose
        else:
            indices = _resample_indices(pose.shape[0], self.num_frames)
            resampled = pose[indices]
        resampled = resampled.astype(np.float32).copy()
        if flip:
            resampled = _flip_pose_horizontally(resampled)
        resampled[..., :2] = np.clip(resampled[..., :2], 0.0, 1.0)
        mask = resampled[..., 2].max(axis=1) > 0
        return resampled, mask

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        video_id = row["video_id"]
        frame_path = _resolve_cache_path(row["frame_cache"])
        pose_path = _resolve_cache_path(row["pose_cache"])
        try:
            frames, _ = load_frames_cache(frame_path)
        except Exception as exc:  # noqa: BLE001
            raise DatasetError(
                f"Frame cache for {video_id} is unavailable: {frame_path}. "
                "Re-run preprocessing.prepare_dataset (frames stage)."
            ) from exc

        rng = np.random
        flip = bool(self.train and self.flip_probability > 0 and rng.random() < self.flip_probability)
        rgb = self._prepare_rgb(frames, rng, flip)

        pose_array: np.ndarray | None = None
        if self.load_pose:
            try:
                pose_array, _, _, _ = load_pose_cache(pose_path)
                if pose_array.shape[0] != len(frames):
                    LOGGER.warning(
                        "Pose/frame length mismatch for %s (%d vs %d); using zero pose.",
                        video_id,
                        pose_array.shape[0],
                        len(frames),
                    )
                    pose_array = None
            except Exception as exc:  # noqa: BLE001
                if self.require_pose or not self.allow_missing_pose:
                    raise DatasetError(
                        f"Pose cache for {video_id} is unavailable: {pose_path}. "
                        "Run the pose preprocessing stage or enable data.allow_missing_pose."
                    ) from exc
                LOGGER.debug("Using zero pose for %s: %s", video_id, exc)
        pose, pose_mask = self._prepare_pose(pose_array, flip)
        return {
            "rgb": torch.from_numpy(rgb),
            "pose": torch.from_numpy(pose),
            "pose_mask": torch.from_numpy(pose_mask),
            "label": int(row["label"]),
            "video_id": video_id,
        }


def _worker_init(worker_id: int) -> None:
    seed = int(torch.initial_seed() % (2**32))
    np.random.seed(seed)
    random.seed(seed)


def build_dataloader(
    config: Mapping[str, Any],
    manifest_path: str | Path,
    class_names: Sequence[str],
    *,
    train: bool,
    batch_size: int | None = None,
    num_workers: int | None = None,
    mode: str = "fusion",
    expected_split: str | None = None,
) -> tuple[CachedUCF101Dataset, DataLoader]:
    training_cfg = config["training"]
    batch_size = int(batch_size if batch_size is not None else training_cfg["batch_size"])
    num_workers = int(num_workers if num_workers is not None else training_cfg.get("num_workers", 2))
    dataset = CachedUCF101Dataset(
        config,
        manifest_path,
        class_names,
        train=train,
        load_pose=mode in {"pose", "fusion"},
        require_pose=mode == "pose" and not bool(config["data"].get("allow_missing_pose", True)),
        expected_split=expected_split,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=bool(training_cfg.get("pin_memory", True)) and torch.cuda.is_available(),
        persistent_workers=bool(training_cfg.get("persistent_workers", True)) and num_workers > 0,
        drop_last=bool(training_cfg.get("drop_last", True)) and train and len(dataset) >= batch_size,
        worker_init_fn=_worker_init if num_workers > 0 else None,
    )
    return dataset, loader
