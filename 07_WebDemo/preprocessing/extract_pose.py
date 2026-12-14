"""YOLOv8n-Pose extraction with largest-person selection and resume support."""

from __future__ import annotations

import argparse
import csv
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from utils.config import load_config, path_for
from utils.device import ultralytics_device
from utils.helpers import save_json
from utils.logger import setup_logger

from .feature_cache import (
    frame_cache_path,
    is_valid_pose_cache,
    load_frames_cache,
    pose_cache_path,
    save_pose_cache,
)


@dataclass
class PoseDetection:
    keypoints: np.ndarray  # [17, 3] normalized x, y, confidence
    bbox: np.ndarray  # [4] normalized x1, y1, x2, y2
    detected: bool
    score: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "keypoints": self.keypoints.tolist(),
            "bbox": self.bbox.tolist(),
            "detected": bool(self.detected),
            "score": float(self.score),
        }


def empty_pose() -> np.ndarray:
    return np.zeros((17, 3), dtype=np.float32)


def normalize_keypoints(keypoints_xy: np.ndarray, width: int, height: int) -> np.ndarray:
    points = np.asarray(keypoints_xy, dtype=np.float32).copy()
    points[..., 0] = np.clip(points[..., 0] / max(float(width), 1.0), 0.0, 1.0)
    points[..., 1] = np.clip(points[..., 1] / max(float(height), 1.0), 0.0, 1.0)
    return points


def select_person(
    boxes_xyxy: np.ndarray,
    boxes_conf: np.ndarray,
    keypoints_xy: np.ndarray,
    keypoints_conf: np.ndarray,
    image_shape: tuple[int, int],
    select: str = "largest",
) -> PoseDetection:
    """Select one person and normalize keypoints/bbox.

    Args:
        boxes_xyxy: ``[N, 4]`` pixel coordinates.
        boxes_conf: ``[N]`` detection scores.
        keypoints_xy: ``[N, 17, 2]`` pixel coordinates.
        keypoints_conf: ``[N, 17]`` keypoint confidence.
        image_shape: ``(height, width)``.
        select: ``largest`` or ``confidence``.
    """
    boxes = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(boxes_conf, dtype=np.float32).reshape(-1)
    points = np.asarray(keypoints_xy, dtype=np.float32)
    confidences = np.asarray(keypoints_conf, dtype=np.float32)
    if boxes.shape[0] == 0 or points.shape[0] == 0:
        return PoseDetection(empty_pose(), np.zeros(4, np.float32), False, 0.0)
    if points.ndim != 3 or points.shape[1:] != (17, 2):
        raise ValueError(f"keypoints_xy must be [N,17,2], got {points.shape}")
    if confidences.ndim != 2 or confidences.shape[1] != 17:
        raise ValueError(f"keypoints_conf must be [N,17], got {confidences.shape}")
    if select == "largest":
        widths = np.clip(boxes[:, 2] - boxes[:, 0], 0, None)
        heights = np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
        index = int(np.argmax(widths * heights))
    elif select == "confidence":
        index = int(np.argmax(scores))
    else:
        raise ValueError("pose.select must be 'largest' or 'confidence'.")
    height, width = int(image_shape[0]), int(image_shape[1])
    normalized_points = normalize_keypoints(points[index], width, height)
    keypoints = np.concatenate(
        [normalized_points, confidences[index, :, None]], axis=1
    ).astype(np.float32)  # [17, 3]
    bbox = boxes[index].copy()
    bbox[[0, 2]] = np.clip(bbox[[0, 2]] / max(float(width), 1.0), 0.0, 1.0)
    bbox[[1, 3]] = np.clip(bbox[[1, 3]] / max(float(height), 1.0), 0.0, 1.0)
    return PoseDetection(keypoints, bbox.astype(np.float32), True, float(scores[index]))


class PoseExtractor:
    """Lazy Ultralytics YOLOv8-pose wrapper.

    The model is loaded only when extraction is actually requested, so the
    Streamlit app can start without downloading weights.
    """

    def __init__(
        self,
        model: str = "yolov8n-pose.pt",
        *,
        device: str = "auto",
        conf: float = 0.25,
        iou: float = 0.5,
        select: str = "largest",
        min_keypoint_confidence: float = 0.0,
        batch_size: int = 16,
    ) -> None:
        self.model_name = str(model)
        self.device = ultralytics_device(device)
        self.conf = float(conf)
        self.iou = float(iou)
        self.select = select
        self.min_keypoint_confidence = float(min_keypoint_confidence)
        self.batch_size = int(batch_size)
        self._model = None
        self._model_lock = threading.Lock()
        self._predict_lock = threading.Lock()

    @property
    def model(self):
        with self._model_lock:
            if self._model is None:
                try:
                    from ultralytics import YOLO
                except ImportError as exc:  # pragma: no cover
                    raise RuntimeError(
                        "Ultralytics is required for pose extraction. Install `ultralytics`."
                    ) from exc
                try:
                    self._model = YOLO(self.model_name)
                except Exception as exc:  # pragma: no cover - weights/network dependent
                    raise RuntimeError(
                        f"Could not load YOLO pose model {self.model_name!r}. "
                        "Download `yolov8n-pose.pt` or set pose.model to a local path. "
                        f"Original error: {exc}"
                    ) from exc
            return self._model

    def extract_batch(self, frames_rgb: Sequence[np.ndarray]) -> list[PoseDetection]:
        if len(frames_rgb) == 0:
            return []
        bgr_frames = [
            cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if frame.ndim == 3 else frame
            for frame in frames_rgb
        ]
        with self._predict_lock:
            results = self.model.predict(
                source=bgr_frames,
                conf=self.conf,
                iou=self.iou,
                device=self.device,
                verbose=False,
            )
        detections: list[PoseDetection] = []
        for result in results:
            shape = result.orig_shape  # (height, width)
            boxes = result.boxes
            keypoints = result.keypoints
            if boxes is None or keypoints is None or len(boxes) == 0:
                detections.append(PoseDetection(empty_pose(), np.zeros(4, np.float32), False, 0.0))
                continue
            boxes_xyxy = boxes.xyxy.detach().cpu().numpy()
            boxes_conf = boxes.conf.detach().cpu().numpy()
            points_xy = keypoints.xy.detach().cpu().numpy()
            points_conf = (
                keypoints.conf.detach().cpu().numpy()
                if keypoints.conf is not None
                else np.zeros(points_xy.shape[:2], dtype=np.float32)
            )
            detections.append(
                select_person(
                    boxes_xyxy,
                    boxes_conf,
                    points_xy,
                    points_conf,
                    image_shape=(int(shape[0]), int(shape[1])),
                    select=self.select,
                )
            )
        return detections

    def extract_frames(
        self, frames_rgb: Sequence[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        detections = self.extract_batch(frames_rgb)
        pose = np.stack([d.keypoints for d in detections], axis=0).astype(np.float32)
        bbox = np.stack([d.bbox for d in detections], axis=0).astype(np.float32)
        detected = np.asarray([d.detected for d in detections], dtype=bool)
        scores = np.asarray([d.score for d in detections], dtype=np.float32)
        return pose, bbox, detected, scores

    def extract_frame(self, frame_rgb: np.ndarray) -> PoseDetection:
        return self.extract_batch([frame_rgb])[0]


def cache_video_pose(
    frame_cache: str | Path,
    pose_output: str | Path,
    *,
    video_id: str,
    source_path: str,
    config: Mapping[str, Any],
    extractor: PoseExtractor | None = None,
    force: bool = False,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    logger = logger or logging.getLogger(__name__)
    expected_frames = int(config["data"]["num_frames"])
    if not force and is_valid_pose_cache(pose_output, expected_frames=expected_frames):
        return {"status": "cached", "video_id": video_id, "path": str(pose_output)}
    try:
        frames, frame_meta = load_frames_cache(frame_cache)
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "failed",
            "video_id": video_id,
            "error": f"Frame cache missing/invalid: {exc}",
        }
    if len(frames) != expected_frames:
        return {
            "status": "failed",
            "video_id": video_id,
            "error": (
                f"Frame cache has {len(frames)} frames but the config expects "
                f"{expected_frames}; rerun the frames stage."
            ),
        }
    extractor = extractor or PoseExtractor(
        model=str(config["pose"].get("model", "yolov8n-pose.pt")),
        device=str(config["pose"].get("device", "auto")),
        conf=float(config["pose"].get("conf", 0.25)),
        iou=float(config["pose"].get("iou", 0.5)),
        select=str(config["pose"].get("select", "largest")),
        min_keypoint_confidence=float(config["pose"].get("min_keypoint_confidence", 0.0)),
        batch_size=int(config["preprocessing"].get("yolo_batch_size", 16)),
    )
    try:
        pose, bbox, detected, _scores = extractor.extract_frames(frames)
        save_pose_cache(
            pose_output,
            pose,
            bbox=bbox,
            detected=detected,
            video_id=video_id,
            source_path=source_path,
            sampled_indices=frame_meta.get("sampled_indices", []),
            image_size=int(frame_meta.get("image_size", config["data"]["image_size"])),
            detection_model=extractor.model_name,
            keypoint_conf_threshold=float(config["pose"].get("min_keypoint_confidence", 0.0)),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Pose extraction failed for %s: %s", video_id, exc)
        return {"status": "failed", "video_id": video_id, "error": str(exc)}
    return {
        "status": "created",
        "video_id": video_id,
        "path": str(pose_output),
        "detected_frames": int(detected.sum()),
        "num_frames": int(len(detected)),
    }


def cache_manifest_poses(
    manifest: str | Path,
    config: Mapping[str, Any],
    *,
    extractor: PoseExtractor | None = None,
    force: bool = False,
    limit: int | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    logger = logger or logging.getLogger(__name__)
    with open(manifest, "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Manifest is empty: {manifest}")
    if limit is not None:
        rows = rows[: int(limit)]
    unique: dict[str, dict[str, Any]] = {row["video_id"]: row for row in rows}
    extractor = extractor or PoseExtractor(
        model=str(config["pose"].get("model", "yolov8n-pose.pt")),
        device=str(config["pose"].get("device", "auto")),
        conf=float(config["pose"].get("conf", 0.25)),
        iou=float(config["pose"].get("iou", 0.5)),
        select=str(config["pose"].get("select", "largest")),
        min_keypoint_confidence=float(config["pose"].get("min_keypoint_confidence", 0.0)),
        batch_size=int(config["preprocessing"].get("yolo_batch_size", 16)),
    )
    results = []
    for index, (video_id, row) in enumerate(unique.items(), start=1):
        class_name = row["class_name"]
        result = cache_video_pose(
            frame_cache_path(config, class_name, video_id),
            pose_cache_path(config, class_name, video_id),
            video_id=video_id,
            source_path=row.get("source_path", ""),
            config=config,
            extractor=extractor,
            force=force,
            logger=logger,
        )
        results.append(result)
        if index % 25 == 0 or index == len(unique):
            logger.info("Pose cache progress: %d/%d", index, len(unique))
    counts: dict[str, int] = {}
    failures = []
    for result in results:
        status = str(result.get("status", "unknown"))
        counts[status] = counts.get(status, 0) + 1
        if status == "failed":
            failures.append(result)
    summary = {"counts": counts, "total": len(results), "failures": failures, "manifest": str(manifest)}
    logger.info("Pose cache: %s", {key: summary[key] for key in ("counts", "total")})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract YOLOv8 pose caches for UCF101.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.batch_size:
        config["preprocessing"]["yolo_batch_size"] = args.batch_size
    if args.device:
        config["pose"]["device"] = args.device
    logger = setup_logger("extract_pose", args.log_file)
    summary = cache_manifest_poses(
        args.manifest, config, force=args.force, limit=args.limit, logger=logger
    )
    if summary["failures"]:
        failures_path = path_for(config, "paths.outputs_root") / "preprocessing" / "pose_failures.json"
        save_json(failures_path, summary)
    raise SystemExit(0 if summary["counts"].get("failed", 0) == 0 else 1)


if __name__ == "__main__":
    main()
