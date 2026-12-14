"""Activity prediction from RGB clips with optional cached/online pose."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch

from preprocessing.extract_pose import PoseExtractor
from utils.video import decode_frames, sample_uniform_indices

from .model_loader import ModelBundle

IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


@dataclass
class Prediction:
    top1_class: str | None
    top1_index: int | None
    confidence: float | None
    top5: list[dict[str, Any]] = field(default_factory=list)
    mode: str = ""
    num_frames: int = 0
    pose_detected: bool = False
    warning: str | None = None
    elapsed_ms: float | None = None
    probabilities: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "top1_class": self.top1_class,
            "top1_index": self.top1_index,
            "confidence": self.confidence,
            "top5": self.top5,
            "mode": self.mode,
            "num_frames": self.num_frames,
            "pose_detected": self.pose_detected,
            "warning": self.warning,
            "elapsed_ms": self.elapsed_ms,
        }


class ActivityPredictor:
    """Runs one checkpoint on a 16-frame (configurable) clip."""

    def __init__(
        self,
        config: Mapping[str, Any],
        bundle: ModelBundle,
        *,
        pose_extractor: PoseExtractor | None = None,
    ) -> None:
        self.config = config
        self.bundle = bundle
        self.model = bundle.model
        self.class_names = bundle.class_names
        self.mode = bundle.mode
        self.device = bundle.device
        self.num_frames = bundle.num_frames
        self.image_size = bundle.image_size
        self.threshold = float(config.get("inference", {}).get("confidence_threshold", 0.0))
        self.top_k_default = max(1, int(config.get("inference", {}).get("top_k", 5)))
        self.pose_extractor = pose_extractor
        self._lock = threading.Lock()
        self.use_amp = bool(config.get("training", {}).get("amp", True)) and self.device.type == "cuda"
        self.model.eval()

    def _ensure_pose_extractor(self) -> PoseExtractor:
        if self.pose_extractor is None:
            pose_cfg = self.config.get("pose", {})
            self.pose_extractor = PoseExtractor(
                model=str(pose_cfg.get("model", "yolov8n-pose.pt")),
                device=str(self.device),
                conf=float(pose_cfg.get("conf", 0.25)),
                iou=float(pose_cfg.get("iou", 0.5)),
                select=str(pose_cfg.get("select", "largest")),
                min_keypoint_confidence=float(pose_cfg.get("min_keypoint_confidence", 0.0)),
                batch_size=int(self.config.get("preprocessing", {}).get("yolo_batch_size", 16)),
            )
        return self.pose_extractor

    def _prepare_rgb(self, frames: Sequence[np.ndarray], indices: np.ndarray) -> torch.Tensor:
        processed = []
        for index in indices:
            frame = frames[int(index)]
            if frame.ndim != 3:
                raise ValueError("Frames must be HxWx3.")
            if frame.shape[0] != self.image_size or frame.shape[1] != self.image_size:
                frame = cv2.resize(
                    frame, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR
                )
            array = frame.astype(np.float32)
            if array.max(initial=0.0) > 1.5:
                array /= 255.0
            processed.append(array)
        clip = np.stack(processed, axis=0)  # [T,H,W,3]
        clip = np.transpose(clip, (0, 3, 1, 2))
        clip = (clip - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(clip.astype(np.float32)).unsqueeze(0).to(self.device)

    @staticmethod
    def _pose_frames(
        poses: Sequence[np.ndarray] | np.ndarray,
        indices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        selected = np.asarray([poses[int(index)] for index in indices], dtype=np.float32)
        if selected.shape[1:] != (17, 3):
            raise ValueError(f"Pose sequence must be [N,17,3], got {selected.shape}.")
        mask = selected[..., 2].max(axis=1) > 0
        return selected, mask

    def predict_frames(
        self,
        frames: Sequence[np.ndarray],
        poses: Sequence[np.ndarray] | np.ndarray | None = None,
        *,
        top_k: int | None = None,
    ) -> Prediction:
        if len(frames) == 0:
            raise ValueError("No frames supplied for prediction.")
        start = time.perf_counter()
        indices = sample_uniform_indices(len(frames), self.num_frames)
        selected_frames = [frames[int(i)] for i in indices]
        pose_detected = False
        warning = None
        pose_array: np.ndarray | None = None
        pose_mask: np.ndarray | None = None

        needs_pose = self.mode in {"pose", "fusion"}
        if poses is not None:
            if len(poses) != len(frames):
                raise ValueError(
                    f"Pose sequence length ({len(poses)}) must match frames ({len(frames)})."
                )
            pose_array, pose_mask = self._pose_frames(poses, indices)
            pose_detected = bool(pose_mask.any())
        elif needs_pose:
            extractor = self._ensure_pose_extractor()
            pose_array, _bbox, detected, _scores = extractor.extract_frames(selected_frames)
            pose_mask = pose_array[..., 2].max(axis=1) > 0
            pose_detected = bool(np.any(detected) or pose_mask.any())

        if self.mode == "pose" and not pose_detected:
            elapsed = (time.perf_counter() - start) * 1000.0
            return Prediction(
                top1_class=None,
                top1_index=None,
                confidence=None,
                top5=[],
                mode=self.mode,
                num_frames=self.num_frames,
                pose_detected=False,
                warning="No person detected in the sampled frames; pose-only prediction withheld.",
                elapsed_ms=elapsed,
            )
        if self.mode == "fusion" and not pose_detected:
            warning = (
                "No person was detected; fusion used RGB with zero-filled pose. "
                "Treat this prediction with caution."
            )

        rgb_tensor = self._prepare_rgb(frames, indices)
        if needs_pose and pose_array is not None:
            pose_tensor = torch.from_numpy(pose_array).unsqueeze(0).to(self.device)
            mask_tensor = torch.from_numpy(pose_mask.astype(bool)).unsqueeze(0).to(self.device)
        else:
            pose_tensor = None
            mask_tensor = None

        with self._lock, torch.no_grad():
            with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                kwargs: dict[str, Any] = {}
                if self.mode in {"rgb", "fusion"}:
                    kwargs["rgb"] = rgb_tensor
                if self.mode in {"pose", "fusion"}:
                    kwargs["pose"] = pose_tensor
                    kwargs["pose_mask"] = mask_tensor
                logits = self.model(**kwargs)["logits"]
                probabilities = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
        k = min(int(top_k or self.top_k_default), len(self.class_names))
        order = np.argsort(-probabilities)[:k]
        top5 = [
            {
                "class_index": int(index),
                "class_name": self.class_names[int(index)],
                "confidence": float(probabilities[int(index)]),
            }
            for index in order
        ]
        confidence = float(probabilities[int(order[0])])
        if self.threshold > 0 and confidence < self.threshold:
            low_warning = (
                f"Top-1 confidence {confidence:.3f} is below the configured threshold "
                f"{self.threshold:.3f}."
            )
            warning = f"{warning} {low_warning}" if warning else low_warning
        elapsed = (time.perf_counter() - start) * 1000.0
        return Prediction(
            top1_class=top5[0]["class_name"],
            top1_index=top5[0]["class_index"],
            confidence=confidence,
            top5=top5,
            mode=self.mode,
            num_frames=self.num_frames,
            pose_detected=pose_detected,
            warning=warning,
            elapsed_ms=elapsed,
            probabilities=probabilities,
        )

    def predict_video(self, video_path: str | Path, *, top_k: int | None = None) -> Prediction:
        """Convenience inference over 16 uniformly sampled video frames."""
        from utils.video import probe_video

        info = probe_video(video_path)
        if info.frame_count <= 0:
            raise ValueError(f"Video has no frames: {video_path}")
        frames, _ = decode_frames(video_path, max_frames=self.num_frames, rgb=True)
        return self.predict_frames(frames, top_k=top_k)
