"""Uploaded-video analysis: sampling, pose extraction, sliding predictions, annotation."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from preprocessing.extract_pose import PoseExtractor
from utils.config import path_for
from utils.helpers import ensure_dir, save_json, safe_stem, utc_now_iso
from utils.video import (
    decode_frames,
    make_browser_friendly,
    probe_video,
    sliding_window_starts,
    write_mp4,
)

from .predictor import ActivityPredictor, Prediction
from .visualization import annotate_frame, to_bgr

ProgressCallback = Callable[[str, float], None]


@dataclass
class TimelinePrediction:
    window_index: int
    start_frame: int
    end_frame: int
    start_s: float
    end_s: float
    top1_class: str | None
    confidence: float | None
    top5: list[dict[str, Any]]
    pose_detected: bool
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VideoAnalysisResult:
    video_path: str
    video_info: dict[str, Any]
    prediction: dict[str, Any]
    timeline: list[dict[str, Any]]
    frame_info: list[dict[str, Any]] = field(default_factory=list)
    annotated_path: str | None = None
    browser_path: str | None = None
    result_json: str | None = None
    analyzed_frames: int = 0
    original_frames: int = 0
    sampled_frames: int = 0
    pose_detected_frames: int = 0
    processing_time_s: float = 0.0
    processing_fps: float = 0.0
    analysis_truncated: bool = False
    timeline_truncated: bool = False
    warnings: list[str] = field(default_factory=list)
    analyzed_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _report(callback: ProgressCallback | None, stage: str, fraction: float) -> None:
    if callback is not None:
        try:
            callback(stage, float(max(0.0, min(1.0, fraction))))
        except Exception:  # noqa: BLE001 - UI progress must never break analysis
            pass


def _pose_extractor_for(
    predictor: ActivityPredictor, config: Mapping[str, Any]
) -> PoseExtractor:
    if predictor.pose_extractor is not None:
        return predictor.pose_extractor
    pose_cfg = config.get("pose", {})
    return PoseExtractor(
        model=str(pose_cfg.get("model", "yolov8n-pose.pt")),
        device=str(predictor.device),
        conf=float(pose_cfg.get("conf", 0.25)),
        iou=float(pose_cfg.get("iou", 0.5)),
        select=str(pose_cfg.get("select", "largest")),
        min_keypoint_confidence=float(pose_cfg.get("min_keypoint_confidence", 0.0)),
        batch_size=int(config.get("preprocessing", {}).get("yolo_batch_size", 16)),
    )


def _extract_pose_sequence(
    extractor: PoseExtractor,
    frames: Sequence[np.ndarray],
    *,
    batch_size: int,
    progress: ProgressCallback | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    poses = []
    boxes = []
    detected = []
    total = len(frames)
    for start in range(0, total, max(1, batch_size)):
        chunk = frames[start:start + max(1, batch_size)]
        detections = extractor.extract_batch(chunk)
        poses.extend([detection.keypoints for detection in detections])
        boxes.extend([detection.bbox for detection in detections])
        detected.extend([detection.detected for detection in detections])
        _report(progress, "pose", 0.10 + 0.45 * min(1.0, (start + len(chunk)) / max(total, 1)))
    return (
        np.stack(poses, axis=0).astype(np.float32),
        np.stack(boxes, axis=0).astype(np.float32),
        np.asarray(detected, dtype=bool),
    )


def analyze_video(
    video_path: str | Path,
    *,
    predictor: ActivityPredictor,
    config: Mapping[str, Any],
    output_dir: str | Path | None = None,
    annotate: bool = True,
    pose_extractor: PoseExtractor | None = None,
    progress_callback: ProgressCallback | None = None,
) -> VideoAnalysisResult:
    """Analyze an uploaded video and optionally render an annotated MP4.

    Predictions are model-generated only. No ground-truth labels are displayed.
    """
    video_path = Path(video_path)
    started = time.perf_counter()
    info = probe_video(video_path)
    _report(progress_callback, "decoding", 0.02)
    max_frames = int(config.get("inference", {}).get("max_analysis_frames", 900))
    max_width = int(config.get("inference", {}).get("max_frame_width", 960))
    scale = min(1.0, max_width / max(info.width, 1))
    target_size = (max(2, int(round(info.width * scale))), max(2, int(round(info.height * scale))))
    frames, source_indices = decode_frames(
        video_path,
        max_frames=max_frames,
        resize=target_size,
        rgb=True,
    )
    _report(progress_callback, "decoding", 0.08)
    if not frames:
        raise ValueError(f"No frames decoded from {video_path}.")
    analysis_truncated = len(frames) < info.frame_count
    warnings: list[str] = []
    if analysis_truncated:
        warnings.append(
            f"Video has {info.frame_count} frames; analysis used {len(frames)} uniformly sampled frames "
            f"(limit {max_frames}). The annotated video preserves the original duration."
        )

    needs_pose = predictor.mode in {"pose", "fusion"}
    poses: np.ndarray | None = None
    boxes: np.ndarray | None = None
    detected: np.ndarray | None = None
    if annotate or needs_pose:
        extractor = pose_extractor or _pose_extractor_for(predictor, config)
        _report(progress_callback, "pose", 0.10)
        poses, boxes, detected = _extract_pose_sequence(
            extractor,
            frames,
            batch_size=int(config.get("preprocessing", {}).get("yolo_batch_size", 16)),
            progress=progress_callback,
        )
        if not detected.any():
            warnings.append(
                "No person was detected in any analyzed frame. Pose-only predictions are withheld."
            )
    _report(progress_callback, "prediction", 0.58)
    with_pose = poses
    main_prediction: Prediction = predictor.predict_frames(frames, poses=with_pose)
    if main_prediction.warning:
        warnings.append(main_prediction.warning)

    # Sliding temporal windows use the model's temporal length, sampled uniformly per window.
    duration = max(info.duration_s, 1e-6)
    effective_fps = len(frames) / duration
    window_seconds = float(config.get("inference", {}).get("timeline_window_seconds", 2.0))
    stride_seconds = float(config.get("inference", {}).get("timeline_stride_seconds", 1.0))
    span_frames = max(predictor.num_frames, int(round(window_seconds * effective_fps)))
    stride_frames = max(1, int(round(stride_seconds * effective_fps)))
    starts = sliding_window_starts(len(frames), span_frames, stride_frames)
    max_windows = int(config.get("inference", {}).get("max_windows", 30))
    timeline_truncated = len(starts) > max_windows
    if timeline_truncated:
        picks = np.linspace(0, len(starts) - 1, num=max_windows)
        starts = [starts[int(round(index))] for index in picks]
        warnings.append(
            f"Timeline contains {max_windows} evenly selected windows (maximum configured)."
        )
    timeline: list[TimelinePrediction] = []
    for window_index, start in enumerate(starts):
        end = min(start + span_frames, len(frames))
        window_poses = poses[start:end] if poses is not None else None
        prediction = predictor.predict_frames(frames[start:end], poses=window_poses)
        start_index = source_indices[start]
        end_index = source_indices[end - 1]
        timeline.append(
            TimelinePrediction(
                window_index=window_index,
                start_frame=int(start_index),
                end_frame=int(end_index),
                start_s=float(start_index / info.fps),
                end_s=float(end_index / info.fps),
                top1_class=prediction.top1_class,
                confidence=prediction.confidence,
                top5=prediction.top5,
                pose_detected=prediction.pose_detected,
                warning=prediction.warning,
            )
        )
        _report(
            progress_callback,
            "timeline",
            0.60 + 0.30 * ((window_index + 1) / max(len(starts), 1)),
        )

    # Per-frame diagnostics. Activity predictions are inherited from the
    # enclosing temporal window, NOT from single-frame classification.
    frame_info: list[dict[str, Any]] = []
    confidence_threshold = float(config.get("inference", {}).get("annotation_conf", 0.25))
    window_bounds = [(start, min(start + span_frames, len(frames))) for start in starts]
    for index in range(len(frames)):
        enclosing = None
        for window_index, (start, end) in enumerate(window_bounds):
            if start <= index < end:
                enclosing = window_index
                break
        if enclosing is None:
            prior = [window_index for window_index, (start, _end) in enumerate(window_bounds) if start <= index]
            enclosing = prior[-1] if prior else 0
        window_result = timeline[enclosing] if timeline else None
        keypoints = poses[index] if poses is not None else None
        visible = int((keypoints[:, 2] >= confidence_threshold).sum()) if keypoints is not None else 0
        frame_info.append(
            {
                "analyzed_index": index,
                "source_frame": int(source_indices[index]),
                "time_s": float(source_indices[index] / info.fps),
                "person_detected": bool(detected[index]) if detected is not None else False,
                "visible_keypoints": visible,
                "window_index": enclosing,
                "window_start_s": float(window_result.start_s) if window_result else None,
                "window_end_s": float(window_result.end_s) if window_result else None,
                "window_prediction": window_result.top1_class if window_result else None,
                "window_confidence": window_result.confidence if window_result else None,
                "prediction_source": "temporal_window",
            }
        )

    annotated_path = None
    browser_path = None
    if annotate:
        out_dir = Path(output_dir) if output_dir else path_for(config, "inference.output_dir")
        ensure_dir(out_dir)
        annotated_path = out_dir / f"{safe_stem(video_path.name)}_annotated.mp4"
        output_fps = max(1.0, info.fps * len(frames) / max(info.frame_count, 1))

        def rendered_frames():
            for index, frame in enumerate(frames):
                annotated = annotate_frame(
                    frame,
                    keypoints=poses[index] if poses is not None else None,
                    bbox=boxes[index] if boxes is not None else None,
                    top1=main_prediction.top1_class,
                    confidence=main_prediction.confidence,
                    status=f"{predictor.mode} model",
                    frame_index=int(source_indices[index]),
                    confidence_threshold=float(config.get("inference", {}).get("annotation_conf", 0.25)),
                )
                yield to_bgr(annotated)

        write_mp4(rendered_frames(), annotated_path, fps=output_fps)
        browser = make_browser_friendly(annotated_path)
        browser_path = browser
        _report(progress_callback, "rendering", 0.95)

    elapsed = time.perf_counter() - started
    result = VideoAnalysisResult(
        video_path=str(video_path),
        video_info=info.to_dict(),
        prediction=main_prediction.to_dict(),
        timeline=[item.to_dict() for item in timeline],
        frame_info=frame_info,
        annotated_path=str(annotated_path) if annotated_path else None,
        browser_path=str(browser_path) if browser_path else None,
        analyzed_frames=len(frames),
        original_frames=info.frame_count,
        sampled_frames=len(frames),
        pose_detected_frames=int(detected.sum()) if detected is not None else 0,
        processing_time_s=elapsed,
        processing_fps=len(frames) / max(elapsed, 1e-9),
        analysis_truncated=analysis_truncated,
        timeline_truncated=timeline_truncated,
        warnings=warnings,
        analyzed_at=utc_now_iso(),
    )
    out_root = Path(output_dir) if output_dir else path_for(config, "inference.output_dir")
    ensure_dir(out_root)
    result_json = out_root / f"{safe_stem(video_path.name)}_analysis.json"
    result.result_json = str(result_json)
    save_json(result_json, result.to_dict())
    _report(progress_callback, "complete", 1.0)
    return result
