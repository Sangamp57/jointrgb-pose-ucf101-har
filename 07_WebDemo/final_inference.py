"""Inference for the final UCF101 model used by the website demo.

The headline model is a Kinetics-400 pretrained R(2+1)D-18 RGB classifier
(91.91% mean top-1 over the three official UCF101 splits).  The demo can also
apply the reported late fusion: rerank the five RGB candidates with 90% RGB
probability and 10% pose probability from the pose baseline (92.04% mean
top-1).  The fusion weight and candidate reranking reproduce the final
benchmark exactly.

The demo also supports a still-image path.  That path is explicitly not the
video benchmark recipe: it repeats one picture into a 16-frame clip so the same
checkpoint can score it, then draws the result back onto the uploaded picture.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

from inference.model_loader import load_bundle
from inference.predictor import ActivityPredictor
from utils.config import load_config
from utils.video import (
    decode_frames,
    make_browser_friendly,
    probe_video,
    sample_uniform_indices,
    write_mp4,
)

ROOT = Path(__file__).resolve().parent
CLASSES_PATH = ROOT / "config" / "classes.json"
CONFIG_PATH = ROOT / "config" / "config.yaml"


def _resolve_checkpoint(relative: str) -> Path:
    candidates = [
        ROOT / "checkpoints" / relative,
        ROOT.parent / "05_Models" / relative,
        ROOT.parent.parent / "05_Models" / relative,
        Path(os.environ.get("HAR_MODELS_DIR", "")) / relative,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


RGB_CHECKPOINT = _resolve_checkpoint("final_r2plus1d_18/split_1/best.pt")
POSE_CHECKPOINT = _resolve_checkpoint("pose_baseline/split_1/best.pt")

POSE_WEIGHT = 0.10
MAX_ANALYSIS_FRAMES = 300
MAX_FRAME_DIM = 640
MAX_TIMELINE_WINDOWS = 8
MODEL_INFO: dict[str, Any] = {
    "name": "R(2+1)D-18 RGB + pose late fusion",
    "short_name": "JointRGB-Pose",
    "backbone": "R(2+1)D-18, Kinetics-400 pretrained",
    "pose_branch": "YOLOv8n-pose + BiLSTM pose classifier",
    "num_classes": 101,
    "dataset": "UCF101",
    "splits": 3,
    "rgb_mean_top1": 0.9191108292480331,
    "fusion_mean_top1": 0.9203628825921054,
    "fusion_mean_top5": 0.9908936152261626,
    "fusion_weight": POSE_WEIGHT,
    "checkpoint_split": 1,
    "checkpoint_test_top1": 0.9180544541369283,
    "checkpoint_fusion_test_top1": 0.9185831350779804,
}


def utc_timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def pretty_class(name: str) -> str:
    """ApplyEyeMakeup -> Apply Eye Makeup, without touching acronyms."""
    if not name:
        return name
    out = [name[0]]
    for char in name[1:]:
        if char.isupper() and out[-1] not in {" ", "-"}:
            out.append(" ")
        out.append(char)
    return "".join(out)


@dataclass
class TopItem:
    class_index: int
    class_name: str
    confidence: float
    rgb_confidence: float | None = None
    pose_confidence: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_index": int(self.class_index),
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 6),
            "rgb_confidence": (
                None if self.rgb_confidence is None else round(float(self.rgb_confidence), 6)
            ),
            "pose_confidence": (
                None if self.pose_confidence is None else round(float(self.pose_confidence), 6)
            ),
        }


@dataclass
class ModelPrediction:
    prediction: str | None
    class_index: int | None
    confidence: float | None
    top5: list[TopItem] = field(default_factory=list)
    elapsed_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prediction": self.prediction,
            "class_index": self.class_index,
            "confidence": None if self.confidence is None else round(float(self.confidence), 6),
            "top5": [item.to_dict() for item in self.top5],
            "elapsed_ms": round(float(self.elapsed_ms), 1),
            **self.extra,
        }


class R2Plus1DRecognizer:
    """Exact inference recipe from the final RGB pilot."""

    def __init__(self, checkpoint: Path = RGB_CHECKPOINT, device: str | None = None) -> None:
        if not checkpoint.exists():
            raise FileNotFoundError(f"RGB checkpoint not found: {checkpoint}")
        self.checkpoint = checkpoint
        self.class_names = list(
            json.loads(CLASSES_PATH.read_text(encoding="utf-8"))["classes"]
        )
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model = r2plus1d_18(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, len(self.class_names))
        self.model.load_state_dict(payload["model"])
        self.model.to(self.device).eval()
        self.transform = R2Plus1D_18_Weights.KINETICS400_V1.transforms()
        config = payload.get("config", {}) or {}
        self.clip_len = int(config.get("clip_len", 16))
        self.target_fps = float(config.get("target_fps", 15.0))
        self.default_clips = int(config.get("val_clips", 3))
        self.epoch = int(payload.get("epoch", 0))
        self.val_top1 = float(payload.get("val_top1", 0.0))
        try:
            torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "2")))
        except (ValueError, RuntimeError):
            pass

    # --- clip sampling (copied from the training/evaluation pilot) ---

    def _offsets(self, src_fps: float) -> list[int]:
        step = float(src_fps) / float(self.target_fps)
        return [int(i * step + 1e-6) for i in range(self.clip_len)]

    def _max_start(self, num_frames: int, src_fps: float) -> int:
        return max(0, num_frames - 1 - self._offsets(src_fps)[-1])

    def _clip_indices(self, num_frames: int, src_fps: float, start: int) -> list[int]:
        last = num_frames - 1
        return [min(start + off, last) for off in self._offsets(src_fps)]

    def _eval_starts(self, num_frames: int, src_fps: float, num_clips: int) -> list[int]:
        hi = self._max_start(num_frames, src_fps)
        if num_clips <= 1:
            return [hi // 2]
        return [int(round(k * hi / (num_clips - 1))) for k in range(num_clips)]

    def _clip_tensor(self, frames: Sequence[np.ndarray], indices: Sequence[int]) -> torch.Tensor:
        stack = np.stack([frames[int(i)] for i in indices], axis=0)
        clip = torch.from_numpy(stack).permute(0, 3, 1, 2)  # T,C,H,W
        return self.transform(clip)  # C,T,H,W

    def _predict_clips(self, clips: Sequence[torch.Tensor]) -> np.ndarray:
        if not clips:
            raise ValueError("No clips to classify.")
        logits: list[torch.Tensor] = []
        with torch.inference_mode():
            for clip in clips:
                batch = clip.unsqueeze(0).to(self.device)
                logits.append(self.model(batch).float().cpu())
        mean_logits = torch.stack(logits, dim=0).mean(dim=0)
        return torch.softmax(mean_logits, dim=1)[0].numpy()

    def predict_frames(
        self,
        frames: Sequence[np.ndarray],
        fps: float | None = None,
        *,
        num_clips: int | None = None,
    ) -> ModelPrediction:
        """Classify a sequence of RGB frames using evenly spaced 16-frame clips."""
        if len(frames) == 0:
            raise ValueError("No frames supplied.")
        start_time = time.perf_counter()
        src_fps = float(fps) if fps and math.isfinite(float(fps)) and float(fps) > 0 else self.target_fps
        clips_wanted = max(1, int(num_clips or self.default_clips))
        if len(frames) < self.clip_len:
            # Very short live buffers: repeat the last frame until a clip is full.
            frames = list(frames) + [frames[-1]] * (self.clip_len - len(frames))
        starts = self._eval_starts(len(frames), src_fps, clips_wanted)
        clips = [
            self._clip_tensor(frames, self._clip_indices(len(frames), src_fps, start))
            for start in starts
        ]
        probabilities = self._predict_clips(clips)
        order = np.argsort(-probabilities)
        top5 = [
            TopItem(
                class_index=int(index),
                class_name=self.class_names[int(index)],
                confidence=float(probabilities[int(index)]),
            )
            for index in order[:5]
        ]
        return ModelPrediction(
            prediction=top5[0].class_name,
            class_index=top5[0].class_index,
            confidence=top5[0].confidence,
            top5=top5,
            elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
            extra={"clips": len(clips), "src_fps": round(src_fps, 3)},
        )

    def predict_video_frames(
        self, frames: Sequence[np.ndarray], fps: float
    ) -> ModelPrediction:
        return self.predict_frames(frames, fps, num_clips=self.default_clips)


class PoseRecognizer:
    """Lazy wrapper around the existing 101-class pose baseline."""

    def __init__(self, checkpoint: Path = POSE_CHECKPOINT, config_path: Path = CONFIG_PATH) -> None:
        if not checkpoint.exists():
            raise FileNotFoundError(f"Pose checkpoint not found: {checkpoint}")
        self.checkpoint = checkpoint
        self.config_path = config_path
        self._predictor: ActivityPredictor | None = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._predictor is not None

    def load(self) -> ActivityPredictor:
        with self._lock:
            if self._predictor is None:
                config = load_config(str(self.config_path))
                config.setdefault("inference", {})["device"] = "auto"
                bundle = load_bundle(self.checkpoint, config, device_spec="auto")
                self._predictor = ActivityPredictor(config, bundle)
            return self._predictor

    def predict_image(self, frame: np.ndarray) -> ModelPrediction:
        """Run the pose classifier on one still image with a single YOLO pass."""
        start = time.perf_counter()
        predictor = self.load()
        extractor = predictor._ensure_pose_extractor()
        pose_array, bbox_array, detected_array, _scores = extractor.extract_frames([frame])
        pose = pose_array[0]
        detected = bool(detected_array[0])

        # The pose model expects a short sequence.  Repeat the still image and
        # its single keypoint set so the same checkpoint sees a valid [T,17,3]
        # input without running YOLO 32 times.
        frames = [frame] * predictor.num_frames
        poses = np.repeat(pose[None, ...], predictor.num_frames, axis=0)
        result = predictor.predict_frames(frames, poses=poses, top_k=5)
        top5 = [
            TopItem(
                class_index=int(item["class_index"]),
                class_name=str(item["class_name"]),
                confidence=float(item["confidence"]),
            )
            for item in result.top5
        ]
        return ModelPrediction(
            prediction=result.top1_class,
            class_index=int(result.top1_index) if result.top1_index is not None else None,
            confidence=float(result.confidence) if result.confidence is not None else None,
            top5=top5,
            elapsed_ms=(time.perf_counter() - start) * 1000.0,
            extra={
                "detected": detected,
                "detected_frames": int(detected),
                "sampled_frames": 1,
                "keypoints": pose.tolist(),
                "bbox": bbox_array[0].tolist(),
                "keypoints_frame_index": 0,
                "warning": result.warning,
            },
        )

    def predict_frames(
        self, frames: Sequence[np.ndarray], *, return_sequence: bool = False
    ) -> ModelPrediction:
        """Run the pose classifier and keep the keypoints used for fusion.

        YOLO is run once on the same 32 frames that the pose model consumes.
        The extracted poses are passed back into the predictor so the model does
        not have to run the detector twice.  ``return_sequence`` adds the sampled
        skeleton track for the uploaded-video annotation; live inference only
        needs the latest keypoints.
        """
        start = time.perf_counter()
        predictor = self.load()
        indices = sample_uniform_indices(len(frames), predictor.num_frames)
        selected = [frames[int(index)] for index in indices]
        extractor = predictor._ensure_pose_extractor()
        pose_array, bbox_array, detected_array, _scores = extractor.extract_frames(selected)

        full_poses = np.zeros((len(frames), 17, 3), dtype=np.float32)
        for index, pose in zip(indices, pose_array):
            full_poses[int(index)] = pose

        result = predictor.predict_frames(frames, poses=full_poses, top_k=5)
        top5 = [
            TopItem(
                class_index=int(item["class_index"]),
                class_name=str(item["class_name"]),
                confidence=float(item["confidence"]),
            )
            for item in result.top5
        ]

        detected_indices = [int(index) for index, detected in zip(indices, detected_array) if detected]
        latest_index = detected_indices[-1] if detected_indices else int(indices[-1])
        latest_slot = int(np.where(indices == latest_index)[0][0]) if len(indices) else 0
        extra: dict[str, Any] = {
            "detected": bool(result.pose_detected),
            "detected_frames": int(detected_array.sum()),
            "sampled_frames": len(indices),
            "keypoints": pose_array[latest_slot].tolist(),
            "bbox": bbox_array[latest_slot].tolist(),
            "keypoints_frame_index": latest_index,
            "warning": result.warning,
        }
        if return_sequence:
            extra["sequence"] = [
                {
                    "frame_index": int(index),
                    "keypoints": pose.tolist(),
                    "bbox": box.tolist(),
                    "detected": bool(detected),
                }
                for index, pose, box, detected in zip(
                    indices, pose_array, bbox_array, detected_array
                )
            ]
        return ModelPrediction(
            prediction=result.top1_class,
            class_index=int(result.top1_index) if result.top1_index is not None else None,
            confidence=float(result.confidence) if result.confidence is not None else None,
            top5=top5,
            elapsed_ms=(time.perf_counter() - start) * 1000.0,
            extra=extra,
        )


def fuse_predictions(
    rgb: ModelPrediction,
    pose: ModelPrediction,
    weight: float = POSE_WEIGHT,
) -> ModelPrediction:
    """Rerank the five RGB candidates with the pose probabilities."""
    if not rgb.top5 or not pose.top5:
        raise ValueError("Both branches need at least one candidate for fusion.")
    pose_scores = {item.class_index: float(item.confidence) for item in pose.top5}
    combined: list[TopItem] = []
    for item in rgb.top5:
        fused = (1.0 - weight) * float(item.confidence) + weight * pose_scores.get(
            item.class_index, 0.0
        )
        combined.append(
            TopItem(
                class_index=item.class_index,
                class_name=item.class_name,
                confidence=fused,
                rgb_confidence=float(item.confidence),
                pose_confidence=pose_scores.get(item.class_index, 0.0),
            )
        )
    combined.sort(key=lambda item: item.confidence, reverse=True)
    return ModelPrediction(
        prediction=combined[0].class_name,
        class_index=combined[0].class_index,
        confidence=combined[0].confidence,
        top5=combined,
        elapsed_ms=0.0,
        extra={
            "changed_from_rgb": combined[0].class_index != rgb.class_index,
            "rgb_prediction": rgb.prediction,
            "rgb_confidence": None if rgb.confidence is None else round(float(rgb.confidence), 6),
            "pose_weight": weight,
        },
    )


class FinalRecognizer:
    """RGB model plus optional pose late fusion for uploaded-video analysis."""

    def __init__(self) -> None:
        self.rgb = R2Plus1DRecognizer()
        self.pose = PoseRecognizer()
        self._infer_lock = threading.Lock()
        self.class_names = self.rgb.class_names

    # --- helpers ---------------------------------------------------------

    @staticmethod
    def _decode(path: Path) -> tuple[list[np.ndarray], float, Any, bool]:
        info = probe_video(path)
        # Downscale large source videos before keeping frames in memory.  A
        # 4K clip otherwise needs gigabytes even for a short analysis, which can
        # kill the container while the browser is waiting for the response.
        scale = min(1.0, MAX_FRAME_DIM / max(1, info.width, info.height))
        target_width = max(2, int(round(info.width * scale)))
        target_height = max(2, int(round(info.height * scale)))
        resize = (target_width, target_height) if scale < 1.0 else None
        # Sequential decoding is much faster than repeated seeks for short
        # browser-recorded WebM files.  For very long videos, fall back to the
        # seek-based helper so the demo does not read the whole file.
        if info.frame_count <= 1800:
            step = max(1, math.ceil(info.frame_count / MAX_ANALYSIS_FRAMES))
            frames: list[np.ndarray] = []
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise ValueError(f"OpenCV could not open video: {path}")
            index = 0
            try:
                while len(frames) < MAX_ANALYSIS_FRAMES:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    if index % step == 0:
                        if resize is not None:
                            frame = cv2.resize(
                                frame, resize, interpolation=cv2.INTER_AREA
                            )
                        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    index += 1
            finally:
                cap.release()
            if not frames:
                raise ValueError(f"No frames could be decoded from {path}.")
        else:
            frames, _indices = decode_frames(
                path, max_frames=MAX_ANALYSIS_FRAMES, resize=resize, rgb=True
            )
        truncated = info.frame_count > len(frames)
        effective_fps = (
            info.fps * len(frames) / max(1, info.frame_count) if truncated else info.fps
        )
        if not math.isfinite(effective_fps) or effective_fps <= 0:
            effective_fps = 25.0
        return frames, float(effective_fps), info, truncated

    def _timeline(
        self, frames: Sequence[np.ndarray], fps: float
    ) -> list[dict[str, Any]]:
        n = len(frames)
        if n == 0:
            return []
        window = max(self.rgb.clip_len, int(round(2.0 * fps)))
        stride = max(1, int(round(1.0 * fps)))
        if n <= window:
            starts = [0]
        else:
            starts = list(range(0, n - window + 1, stride))
            if (n - window) - starts[-1] > max(1, stride // 2):
                starts.append(n - window)
            if len(starts) > MAX_TIMELINE_WINDOWS:
                picks = np.linspace(0, len(starts) - 1, MAX_TIMELINE_WINDOWS)
                starts = [starts[int(round(i))] for i in picks]
        entries: list[dict[str, Any]] = []
        for idx, start in enumerate(starts):
            end = min(n, start + window)
            segment = list(frames[start:end])
            if len(segment) < self.rgb.clip_len:
                segment = segment + [segment[-1]] * (self.rgb.clip_len - len(segment))
            prediction = self.rgb.predict_frames(segment, fps, num_clips=1)
            entries.append(
                {
                    "index": idx,
                    "start_s": round(start / fps, 2),
                    "end_s": round(end / fps, 2),
                    "prediction": prediction.prediction,
                    "confidence": round(float(prediction.confidence or 0.0), 4),
                    "class_index": prediction.class_index,
                }
            )
        return entries

    @staticmethod
    def _draw_skeleton(
        frame_bgr: np.ndarray,
        keypoints: Sequence[Sequence[float]],
        threshold: float = 0.45,
    ) -> np.ndarray:
        """Draw the 17-joint COCO skeleton in normalized coordinates."""
        if not keypoints:
            return frame_bgr
        height, width = frame_bgr.shape[:2]
        edges = (
            (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
            (12, 14), (14, 16),
        )
        points: list[tuple[int, int] | None] = []
        for point in keypoints:
            if len(point) < 3 or float(point[2]) < threshold:
                points.append(None)
                continue
            x = int(round(float(point[0]) * width))
            y = int(round(float(point[1]) * height))
            if 0 <= x < width and 0 <= y < height:
                points.append((x, y))
            else:
                points.append(None)

        valid_count = sum(point is not None for point in points)
        if valid_count < 3:
            return frame_bgr
        line_width = max(2, int(round(width / 320)))
        radius = max(3, int(round(width / 220)))
        max_edge = math.hypot(width, height) * 0.55
        if valid_count >= 10:
            for first, second in edges:
                if points[first] is None or points[second] is None:
                    continue
                if math.dist(points[first], points[second]) > max_edge:
                    continue
                cv2.line(
                    frame_bgr,
                    points[first],
                    points[second],
                    (120, 255, 170),
                    line_width,
                    cv2.LINE_AA,
                )
        for point in points:
            if point is None:
                continue
            cv2.circle(frame_bgr, point, radius + 1, (10, 30, 20), -1, cv2.LINE_AA)
            cv2.circle(frame_bgr, point, radius, (245, 255, 250), -1, cv2.LINE_AA)
        return frame_bgr

    @staticmethod
    def _draw_label(
        frame_bgr: np.ndarray,
        headline: str,
        confidence: float,
        mode: str,
        window_label: str | None = None,
    ) -> np.ndarray:
        height, width = frame_bgr.shape[:2]
        overlay = frame_bgr.copy()
        bar_height = max(74, int(height * 0.20))
        cv2.rectangle(overlay, (0, 0), (width, bar_height), (8, 15, 26), -1)
        cv2.addWeighted(overlay, 0.78, frame_bgr, 0.22, 0, frame_bgr)
        pad = max(10, int(width * 0.025))
        small = max(0.42, min(0.62, width / 1100.0))
        large = max(0.72, min(1.25, width / 560.0))
        cv2.putText(
            frame_bgr,
            f"JOINTRGB-POSE  |  {mode.upper()}",
            (pad, int(bar_height * 0.26)),
            cv2.FONT_HERSHEY_SIMPLEX,
            small,
            (125, 226, 209),
            max(1, int(width / 900)),
            cv2.LINE_AA,
        )
        cv2.putText(
            frame_bgr,
            f"{headline}  {confidence * 100:.1f}%",
            (pad, int(bar_height * 0.70)),
            cv2.FONT_HERSHEY_SIMPLEX,
            large,
            (245, 250, 255),
            max(2, int(width / 480)),
            cv2.LINE_AA,
        )
        if window_label:
            cv2.putText(
                frame_bgr,
                window_label,
                (pad, height - pad),
                cv2.FONT_HERSHEY_SIMPLEX,
                small,
                (200, 220, 240),
                max(1, int(width / 900)),
                cv2.LINE_AA,
            )
        cv2.rectangle(
            frame_bgr,
            (0, 0),
            (width - 1, height - 1),
            (34, 56, 80),
            max(1, int(width / 700)),
        )
        return frame_bgr

    @staticmethod
    def _display_frame(frame_rgb: np.ndarray) -> np.ndarray:
        """Upscale small stills before drawing the label, for a cleaner card."""
        height, width = frame_rgb.shape[:2]
        longest = max(height, width)
        if longest >= 640 or longest <= 0:
            return frame_rgb
        scale = 640.0 / longest
        return cv2.resize(
            frame_rgb,
            (max(2, int(round(width * scale))), max(2, int(round(height * scale)))),
            interpolation=cv2.INTER_CUBIC,
        )

    def _render_frame(
        self,
        frame_rgb: np.ndarray,
        headline: str,
        confidence: float,
        mode: str,
        keypoints: Sequence[Sequence[float]] | None = None,
        window_label: str | None = None,
    ) -> np.ndarray:
        bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        if keypoints:
            self._draw_skeleton(bgr, keypoints)
        return self._draw_label(
            bgr, pretty_class(headline), confidence, mode, window_label
        )

    @staticmethod
    def _save_still(frame_bgr: np.ndarray, path: Path, quality: int = 92) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        ok = cv2.imwrite(
            str(path), frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        )
        if not ok:
            raise ValueError(f"Could not write annotated image: {path}")
        return path

    def _annotate(
        self,
        frames: Sequence[np.ndarray],
        fps: float,
        headline: str,
        confidence: float,
        mode: str,
        timeline: Sequence[dict[str, Any]],
        output_path: Path,
        pose_sequence: Sequence[dict[str, Any]] | None = None,
    ) -> Path:
        entries = list(timeline)
        pose_lookup = {
            int(item["frame_index"]): item
            for item in (pose_sequence or [])
            if item.get("detected")
        }
        pose_keys = sorted(pose_lookup)
        bgr_frames: list[np.ndarray] = []
        for frame_idx, frame_rgb in enumerate(frames):
            t = frame_idx / max(fps, 1e-6)
            current = None
            for entry in entries:
                if float(entry["start_s"]) <= t < float(entry["end_s"]) or (
                    entry is entries[-1] and t >= float(entry["start_s"])
                ):
                    current = entry
                    break
            label = str(current["prediction"]) if current else headline
            conf = float(current["confidence"]) if current else confidence
            window_text = None
            if current:
                window_text = (
                    f"Window {current['index'] + 1}/{len(entries)}  "
                    f"{current['start_s']:.1f}-{current['end_s']:.1f}s"
                )
            keypoints = None
            if pose_keys:
                nearest = min(pose_keys, key=lambda index: abs(index - frame_idx))
                keypoints = pose_lookup[nearest]["keypoints"]
            bgr_frames.append(
                self._render_frame(frame_rgb, label, conf, mode, keypoints, window_text)
            )
        write_mp4(bgr_frames, output_path, fps=max(1.0, fps), fourcc="mp4v")
        web_path = make_browser_friendly(output_path)
        return web_path

    # --- public API -------------------------------------------------------

    def analyze_image(
        self, path: str | Path, *, output_dir: str | Path, use_pose: bool = True
    ) -> dict[str, Any]:
        """Classify one still image and annotate that same picture.

        This is deliberately labelled as still-image mode: the 16-frame video
        model receives the same frame repeated, so it is a single-frame check,
        not the three-clip UCF101 benchmark recipe.
        """
        path = Path(path)
        run_dir = Path(output_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()

        try:
            with Image.open(path) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
                source_width, source_height = image.size
                if max(image.size) > MAX_FRAME_DIM:
                    image.thumbnail(
                        (MAX_FRAME_DIM, MAX_FRAME_DIM), Image.Resampling.LANCZOS
                    )
                frame = np.asarray(image).copy()
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Could not read the uploaded image: {exc}") from exc
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("The uploaded image could not be converted to RGB.")

        warnings = [
            "Still-image mode repeats the picture into a 16-frame clip. "
            "Treat this as a single-frame check, not the video benchmark."
        ]
        if max(source_width, source_height) > MAX_FRAME_DIM:
            warnings.append(
                f"Image was downscaled to {MAX_FRAME_DIM}px on the long side for inference."
            )
        frames = [frame] * self.rgb.clip_len
        with self._infer_lock:
            rgb = self.rgb.predict_frames(frames, fps=self.rgb.target_fps, num_clips=1)
            pose: ModelPrediction | None = None
            if use_pose:
                try:
                    pose = self.pose.predict_image(frame)
                except Exception as exc:  # noqa: BLE001
                    warnings.append(f"Pose branch unavailable: {exc}")
            fusion = None
            if pose is not None and pose.top5 and pose.extra.get("detected", True):
                fusion = fuse_predictions(rgb, pose)
            elif use_pose and pose is not None:
                warnings.append(
                    "No person was detected by the pose branch; showing the RGB result only."
                )

        headline = fusion or rgb
        mode = "RGB + Pose" if fusion is not None else "RGB"
        if rgb.confidence is not None and float(rgb.confidence) < 0.50:
            warnings.append(
                "Low RGB confidence "
                f"({float(rgb.confidence) * 100:.1f}%): this picture may not match any "
                "of the 101 UCF101 actions. Treat the label as a nearest-class guess."
            )
        keypoints = None
        if pose is not None and pose.extra.get("detected"):
            keypoints = pose.extra.get("keypoints")
        annotated_bgr = self._render_frame(
            self._display_frame(frame),
            str(headline.prediction),
            float(headline.confidence or 0.0),
            mode,
            keypoints,
            "single image",
        )
        image_path = self._save_still(annotated_bgr, run_dir / "annotated.jpg")
        elapsed = time.perf_counter() - started
        return {
            "ok": True,
            "media_type": "image",
            "model": MODEL_INFO,
            "media": {
                "type": "image",
                "width": int(frame.shape[1]),
                "height": int(frame.shape[0]),
                "source_width": int(source_width),
                "source_height": int(source_height),
            },
            "rgb": rgb.to_dict(),
            "pose": None if pose is None else pose.to_dict(),
            "fusion": None if fusion is None else fusion.to_dict(),
            "headline": {
                **headline.to_dict(),
                "mode": mode,
            },
            "timeline": [],
            "timeline_mode": None,
            "image_url": f"/outputs/{run_dir.name}/{image_path.name}",
            "keyframe_url": f"/outputs/{run_dir.name}/{image_path.name}",
            "video_url": None,
            "warnings": warnings,
            "processing_time_s": round(elapsed, 3),
            "analyzed_frames": 1,
            "pose_detected": None if pose is None else bool(pose.extra.get("detected")),
        }

    def analyze_video(
        self, path: str | Path, *, output_dir: str | Path, use_pose: bool = True
    ) -> dict[str, Any]:
        path = Path(path)
        run_dir = Path(output_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        frames, fps, info, truncated = self._decode(path)
        warnings: list[str] = []
        if truncated:
            warnings.append(
                f"Analysed a uniform {len(frames)}-frame sample of the video "
                f"({info.frame_count} frames total) to keep the demo responsive."
            )
        if max(info.width, info.height) > MAX_FRAME_DIM:
            warnings.append(
                f"Source video was downscaled to {MAX_FRAME_DIM}px on the long side "
                "to keep memory bounded."
            )
        with self._infer_lock:
            rgb = self.rgb.predict_video_frames(frames, fps)
            pose: ModelPrediction | None = None
            if use_pose:
                try:
                    pose = self.pose.predict_frames(frames, return_sequence=True)
                except Exception as exc:  # noqa: BLE001
                    warnings.append(f"Pose branch unavailable: {exc}")
            fusion = None
            if pose is not None and pose.top5 and pose.extra.get("detected", True):
                fusion = fuse_predictions(rgb, pose)
            elif use_pose and pose is not None:
                warnings.append(
                    "No person was detected by the pose branch; showing the RGB result only."
                )
            timeline = self._timeline(frames, fps)
        headline = fusion or rgb
        mode = "RGB + Pose" if fusion is not None else "RGB"
        if rgb.confidence is not None and float(rgb.confidence) < 0.50:
            warnings.append(
                "Low RGB confidence "
                f"({float(rgb.confidence) * 100:.1f}%): this clip may not match any "
                "of the 101 UCF101 actions. Treat the label as a nearest-class guess."
            )
        annotated = self._annotate(
            frames,
            fps,
            str(headline.prediction),
            float(headline.confidence or 0.0),
            mode,
            timeline,
            run_dir / "annotated.mp4",
            pose_sequence=pose.extra.get("sequence") if pose is not None else None,
        )

        # Save one still from the actual upload so the result page can show the
        # headline prediction next to the picture the model saw.
        keyframe_index = len(frames) // 2
        keyframe_keypoints = None
        if pose is not None:
            detected_sequence = [
                item
                for item in (pose.extra.get("sequence") or [])
                if item.get("detected")
            ]
            if detected_sequence:
                nearest = min(
                    detected_sequence,
                    key=lambda item: abs(int(item["frame_index"]) - keyframe_index),
                )
                keyframe_keypoints = nearest.get("keypoints")
        keyframe_bgr = self._render_frame(
            self._display_frame(frames[keyframe_index]),
            str(headline.prediction),
            float(headline.confidence or 0.0),
            mode,
            keyframe_keypoints,
            "representative frame",
        )
        keyframe_path = self._save_still(keyframe_bgr, run_dir / "keyframe.jpg")

        elapsed = time.perf_counter() - started
        return {
            "ok": True,
            "media_type": "video",
            "model": MODEL_INFO,
            "video": {
                "fps": round(float(info.fps), 3),
                "effective_fps": round(float(fps), 3),
                "frame_count": int(info.frame_count),
                "analyzed_frames": len(frames),
                "width": int(info.width),
                "height": int(info.height),
                "duration_s": round(float(info.duration_s), 2),
                "truncated": bool(truncated),
            },
            "rgb": rgb.to_dict(),
            "pose": None if pose is None else pose.to_dict(),
            "fusion": None if fusion is None else fusion.to_dict(),
            "headline": {
                **headline.to_dict(),
                "mode": mode,
            },
            "timeline": timeline,
            "timeline_mode": "RGB",
            "video_url": f"/outputs/{run_dir.name}/{annotated.name}",
            "keyframe_url": f"/outputs/{run_dir.name}/{keyframe_path.name}",
            "image_url": None,
            "warnings": warnings,
            "processing_time_s": round(elapsed, 3),
            "analyzed_frames": len(frames),
            "pose_detected": None if pose is None else bool(pose.extra.get("detected")),
        }

_RECOGNIZER: FinalRecognizer | None = None
_RECOGNIZER_LOCK = threading.Lock()


def get_recognizer() -> FinalRecognizer:
    global _RECOGNIZER
    if _RECOGNIZER is None:
        with _RECOGNIZER_LOCK:
            if _RECOGNIZER is None:
                _RECOGNIZER = FinalRecognizer()
    return _RECOGNIZER
