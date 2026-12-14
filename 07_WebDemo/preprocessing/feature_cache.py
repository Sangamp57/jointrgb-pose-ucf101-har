"""Resumable per-video feature cache for JPEG frames and pose sequences.

The cache is keyed by video (not by split), because the same UCF101 video can
appear in different official splits. Split manifests reference the shared
cache, avoiding duplicate extraction.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from utils.config import path_for
from utils.helpers import ensure_dir
from utils.video import decode_jpeg, encode_jpeg

COCO_KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]


class CacheError(RuntimeError):
    """Raised when a cached feature is missing or corrupt."""


@dataclass(frozen=True)
class FrameCacheInfo:
    num_frames: int
    image_size: int
    num_keypoints: int = 17


def frames_root(config: Mapping[str, Any]) -> Path:
    return path_for(config, "paths.processed_root") / "frames"


def poses_root(config: Mapping[str, Any]) -> Path:
    return path_for(config, "paths.processed_root") / "poses"


def manifests_root(config: Mapping[str, Any]) -> Path:
    # Source split manifests live under paths.splits_root. The processed
    # copies and dataset.json are written later by the manifest stage.
    return path_for(config, "paths.splits_root")


def frame_cache_path(config: Mapping[str, Any], class_name: str, video_id: str) -> Path:
    return frames_root(config) / class_name / f"{video_id}.npz"


def pose_cache_path(config: Mapping[str, Any], class_name: str, video_id: str) -> Path:
    return poses_root(config) / class_name / f"{video_id}.npz"


def split_manifest_dir(config: Mapping[str, Any], split: int) -> Path:
    return manifests_root(config) / f"split_{int(split)}"


def split_manifest_path(config: Mapping[str, Any], split: int, subset: str) -> Path:
    return split_manifest_dir(config, split) / f"{subset}.csv"


def _atomic_savez(path: str | Path, **arrays: Any) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        with open(tmp, "wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass
    return path


def save_frames_cache(
    path: str | Path,
    frames_rgb: Sequence[np.ndarray],
    *,
    video_id: str,
    source_path: str,
    sampled_indices: Sequence[int],
    orig_fps: float,
    orig_frame_count: int,
    jpeg_quality: int = 92,
) -> Path:
    if not frames_rgb:
        raise CacheError("Cannot cache an empty frame list.")
    encoded = [encode_jpeg(frame, quality=jpeg_quality) for frame in frames_rgb]
    lengths = np.asarray([len(blob) for blob in encoded], dtype=np.int64)
    blob = np.frombuffer(b"".join(encoded), dtype=np.uint8)
    image_size = int(frames_rgb[0].shape[0])
    return _atomic_savez(
        path,
        format=np.asarray("jpeg"),
        jpeg_blob=blob,
        jpeg_lengths=lengths,
        num_frames=np.asarray(len(frames_rgb), dtype=np.int32),
        image_size=np.asarray(image_size, dtype=np.int32),
        sampled_indices=np.asarray(sampled_indices, dtype=np.int64),
        video_id=np.asarray(video_id),
        source_path=np.asarray(str(source_path)),
        orig_fps=np.asarray(float(orig_fps), dtype=np.float32),
        orig_frame_count=np.asarray(int(orig_frame_count), dtype=np.int32),
        jpeg_quality=np.asarray(int(jpeg_quality), dtype=np.int32),
    )


def _meta_from_npz(data: Any) -> dict[str, Any]:
    def scalar(key: str, default: Any = None) -> Any:
        if key not in data:
            return default
        value = data[key]
        return value.item() if getattr(value, "shape", None) == () else value

    return {
        "video_id": str(scalar("video_id", "")),
        "source_path": str(scalar("source_path", "")),
        "num_frames": int(scalar("num_frames", 0)),
        "image_size": int(scalar("image_size", 224)),
        "orig_fps": float(scalar("orig_fps", 30.0)),
        "orig_frame_count": int(scalar("orig_frame_count", 0)),
        "sampled_indices": np.asarray(data["sampled_indices"]).tolist() if "sampled_indices" in data else [],
    }


def load_frames_cache(
    path: str | Path,
    expected_frames: int | None = None,
    image_size: int | None = None,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise CacheError(f"Frame cache not found: {path}")
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = _meta_from_npz(data)
            if "format" in data and str(data["format"].item()) == "jpeg":
                lengths = np.asarray(data["jpeg_lengths"], dtype=np.int64)
                blob = np.asarray(data["jpeg_blob"], dtype=np.uint8)
                offsets = np.concatenate([[0], np.cumsum(lengths)])
                frames = [
                    decode_jpeg(blob[offsets[i]:offsets[i + 1]])
                    for i in range(len(lengths))
                ]
            elif "frames" in data:
                frames = [np.asarray(frame, dtype=np.uint8) for frame in data["frames"]]
            else:
                raise CacheError(f"Unknown frame cache format in {path}")
    except (OSError, ValueError, KeyError) as exc:
        raise CacheError(f"Could not read frame cache {path}: {exc}") from exc
    if expected_frames is not None and len(frames) != int(expected_frames):
        raise CacheError(f"{path} contains {len(frames)} frames, expected {expected_frames}.")
    if image_size is not None:
        if any(frame.shape[0] != int(image_size) or frame.shape[1] != int(image_size) for frame in frames):
            raise CacheError(f"{path} does not contain {image_size}x{image_size} frames.")
    return frames, meta


def save_pose_cache(
    path: str | Path,
    pose: np.ndarray,
    *,
    bbox: np.ndarray | None,
    detected: np.ndarray | None,
    video_id: str,
    source_path: str,
    sampled_indices: Sequence[int],
    image_size: int,
    detection_model: str,
    keypoint_conf_threshold: float = 0.0,
) -> Path:
    pose = np.asarray(pose, dtype=np.float16)
    if pose.ndim != 3 or pose.shape[1:] != (17, 3):
        raise CacheError(f"pose must be [T,17,3], got {pose.shape}")
    time = pose.shape[0]
    bbox_array = np.asarray(bbox, dtype=np.float16) if bbox is not None else np.zeros((time, 4), np.float16)
    detected_array = np.asarray(detected, dtype=np.bool_) if detected is not None else np.ones(time, np.bool_)
    return _atomic_savez(
        path,
        pose=pose,
        bbox=bbox_array,
        detected=detected_array,
        num_frames=np.asarray(time, dtype=np.int32),
        sampled_indices=np.asarray(sampled_indices, dtype=np.int64),
        video_id=np.asarray(video_id),
        source_path=np.asarray(str(source_path)),
        image_size=np.asarray(int(image_size), dtype=np.int32),
        detection_model=np.asarray(str(detection_model)),
        keypoint_conf_threshold=np.asarray(float(keypoint_conf_threshold), dtype=np.float32),
        keypoint_names=np.asarray(COCO_KEYPOINT_NAMES),
    )


def load_pose_cache(
    path: str | Path,
    expected_frames: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise CacheError(f"Pose cache not found: {path}")
    try:
        with np.load(path, allow_pickle=False) as data:
            pose = np.asarray(data["pose"], dtype=np.float32)
            bbox = np.asarray(data["bbox"], dtype=np.float32) if "bbox" in data else np.zeros((pose.shape[0], 4), np.float32)
            detected = np.asarray(data["detected"], dtype=bool) if "detected" in data else np.ones(pose.shape[0], bool)
            meta = _meta_from_npz(data)
            meta["detection_model"] = str(data["detection_model"].item()) if "detection_model" in data else ""
    except (OSError, ValueError, KeyError) as exc:
        raise CacheError(f"Could not read pose cache {path}: {exc}") from exc
    if pose.ndim != 3 or pose.shape[1:] != (17, 3):
        raise CacheError(f"Pose cache {path} has invalid shape {pose.shape}.")
    if expected_frames is not None and pose.shape[0] != int(expected_frames):
        raise CacheError(f"{path} contains {pose.shape[0]} pose frames, expected {expected_frames}.")
    return pose, bbox, detected, meta


def is_valid_frames_cache(
    path: str | Path,
    *,
    expected_frames: int | None = None,
    image_size: int | None = None,
) -> bool:
    """Check a frame cache against the current clip length and image size.

    The expected values matter: a cache created with 16 frames at 224px is not
    valid for a 32-frame, 256px experiment even though the file itself is fine.
    """
    try:
        with np.load(path, allow_pickle=False) as data:
            if "num_frames" not in data:
                return False
            count = int(np.asarray(data["num_frames"]).item())
            if count <= 0:
                return False
            if expected_frames is not None and count != int(expected_frames):
                return False
            cached_size = int(np.asarray(data["image_size"]).item()) if "image_size" in data else None
            if image_size is not None and cached_size != int(image_size):
                return False
            if "format" in data and str(data["format"].item()) == "jpeg":
                return "jpeg_blob" in data and "jpeg_lengths" in data and len(data["jpeg_lengths"]) == count
            return "frames" in data and len(data["frames"]) == count
    except (OSError, ValueError, KeyError):
        return False


def is_valid_pose_cache(
    path: str | Path,
    *,
    expected_frames: int | None = None,
) -> bool:
    try:
        with np.load(path, allow_pickle=False) as data:
            if "pose" not in data:
                return False
            pose = data["pose"]
            if pose.ndim != 3 or pose.shape[1:] != (17, 3) or pose.shape[0] <= 0:
                return False
            if expected_frames is not None and pose.shape[0] != int(expected_frames):
                return False
            return True
    except (OSError, ValueError, KeyError):
        return False


def cache_stats(config: Mapping[str, Any]) -> dict[str, int]:
    frame_root = frames_root(config)
    pose_root = poses_root(config)
    frames = sum(1 for _ in frame_root.rglob("*.npz")) if frame_root.exists() else 0
    poses = sum(1 for _ in pose_root.rglob("*.npz")) if pose_root.exists() else 0
    return {"video_frame_caches": frames, "pose_caches": poses}


def cache_status(config: Mapping[str, Any], class_name: str, video_id: str) -> dict[str, bool]:
    expected_frames = int(config["data"]["num_frames"])
    image_size = int(config["data"]["image_size"])
    return {
        "frames": is_valid_frames_cache(
            frame_cache_path(config, class_name, video_id),
            expected_frames=expected_frames,
            image_size=image_size,
        ),
        "pose": is_valid_pose_cache(
            pose_cache_path(config, class_name, video_id),
            expected_frames=expected_frames,
        ),
    }
