"""OpenCV skeleton and prediction overlays (RGB frames)."""

from __future__ import annotations

import cv2
import numpy as np

KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

# COCO-17 skeleton connections.
SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (0, 5), (0, 6), (5, 6),
    (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

LEFT_JOINTS = {1, 3, 5, 7, 9, 11, 13, 15}
RIGHT_JOINTS = {2, 4, 6, 8, 10, 12, 14, 16}
COLOR_LEFT = (255, 153, 51)     # RGB orange
COLOR_RIGHT = (0, 210, 255)     # RGB cyan
COLOR_CENTER = (255, 230, 80)   # RGB yellow
COLOR_BOX = (85, 255, 180)      # RGB mint
COLOR_LOW = (255, 95, 95)
COLOR_MID = (255, 200, 75)
COLOR_HIGH = (80, 235, 120)


def _pixel_points(keypoints: np.ndarray, width: int, height: int, normalized: bool) -> np.ndarray:
    points = np.asarray(keypoints, dtype=np.float32)[:, :2].copy()
    if normalized:
        points[:, 0] *= max(width - 1, 1)
        points[:, 1] *= max(height - 1, 1)
    return points


def _joint_color(confidence: float) -> tuple[int, int, int]:
    if confidence >= 0.6:
        return COLOR_HIGH
    if confidence >= 0.3:
        return COLOR_MID
    return COLOR_LOW


def draw_pose(
    image_rgb: np.ndarray,
    keypoints: np.ndarray,
    bbox: np.ndarray | None = None,
    *,
    normalized: bool = True,
    confidence_threshold: float = 0.25,
    draw_box: bool = True,
    line_thickness: int | None = None,
    radius: int | None = None,
) -> np.ndarray:
    """Draw a 17-keypoint COCO skeleton and optional person box on an RGB frame."""
    if image_rgb.ndim != 3:
        raise ValueError("image_rgb must be HxWx3.")
    output = image_rgb.copy()
    height, width = output.shape[:2]
    thickness = line_thickness or max(1, int(round(width / 420)))
    point_radius = radius or max(2, int(round(width / 360)))
    keypoints = np.asarray(keypoints, dtype=np.float32)
    if keypoints.shape[0] < 17:
        raise ValueError(f"Expected 17 keypoints, got {keypoints.shape[0]}.")
    points = _pixel_points(keypoints[:17], width, height, normalized)

    if draw_box and bbox is not None:
        box = np.asarray(bbox, dtype=np.float32).reshape(-1)
        if box.size == 4 and np.any(box):
            if normalized:
                x1, y1, x2, y2 = (
                    int(np.clip(box[0], 0, 1) * (width - 1)),
                    int(np.clip(box[1], 0, 1) * (height - 1)),
                    int(np.clip(box[2], 0, 1) * (width - 1)),
                    int(np.clip(box[3], 0, 1) * (height - 1)),
                )
            else:
                x1, y1, x2, y2 = map(int, box.tolist())
            cv2.rectangle(output, (x1, y1), (x2, y2), COLOR_BOX, thickness + 1, cv2.LINE_AA)

    for left, right in SKELETON:
        if keypoints[left, 2] < confidence_threshold or keypoints[right, 2] < confidence_threshold:
            continue
        if left in LEFT_JOINTS or right in LEFT_JOINTS:
            color = COLOR_LEFT
        elif left in RIGHT_JOINTS or right in RIGHT_JOINTS:
            color = COLOR_RIGHT
        else:
            color = COLOR_CENTER
        p1 = tuple(np.rint(points[left]).astype(int).tolist())
        p2 = tuple(np.rint(points[right]).astype(int).tolist())
        cv2.line(output, p1, p2, color, thickness, cv2.LINE_AA)

    for index in range(17):
        confidence = float(keypoints[index, 2])
        if confidence < confidence_threshold:
            continue
        center = tuple(np.rint(points[index]).astype(int).tolist())
        cv2.circle(output, center, point_radius + 1, (10, 15, 25), -1, cv2.LINE_AA)
        cv2.circle(output, center, point_radius, _joint_color(confidence), -1, cv2.LINE_AA)
    return output


def _draw_banner(
    image: np.ndarray,
    lines: list[str],
    *,
    origin: tuple[int, int] = (12, 12),
    font_scale: float | None = None,
    accent: tuple[int, int, int] = (120, 170, 255),
) -> np.ndarray:
    height, width = image.shape[:2]
    scale = font_scale or max(0.42, min(0.9, width / 1100))
    thickness = max(1, int(round(scale * 1.7)))
    line_height = int(round(28 * scale + 8))
    widths = [cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0] for line in lines]
    box_width = min(width - 2 * origin[0], max(widths, default=0) + 28)
    box_height = line_height * len(lines) + 16
    x, y = origin
    overlay = image.copy()
    cv2.rectangle(
        overlay,
        (x, y),
        (x + box_width, y + box_height),
        (8, 12, 22),
        -1,
    )
    cv2.addWeighted(overlay, 0.78, image, 0.22, 0, image)
    cv2.rectangle(image, (x, y), (x + 4, y + box_height), accent, -1)
    for index, line in enumerate(lines):
        baseline_y = y + 16 + index * line_height + int(18 * scale)
        cv2.putText(
            image,
            line,
            (x + 16, baseline_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (245, 248, 255),
            thickness,
            cv2.LINE_AA,
        )
    return image


def annotate_prediction(
    image_rgb: np.ndarray,
    *,
    top1: str | None,
    confidence: float | None,
    fps: float | None = None,
    status: str | None = None,
    frame_index: int | None = None,
) -> np.ndarray:
    """Add a clearly labelled model prediction banner (never ground truth)."""
    output = image_rgb.copy()
    lines = []
    if top1 is not None and confidence is not None:
        lines.append(f"MODEL PREDICTION: {top1.replace('_', ' ')}  {confidence * 100:5.1f}%")
    else:
        lines.append("MODEL PREDICTION: waiting for temporal window")
    secondary = []
    if status:
        secondary.append(status)
    if fps is not None:
        secondary.append(f"processing {fps:.1f} FPS")
    if frame_index is not None:
        secondary.append(f"frame {frame_index}")
    if secondary:
        lines.append(" | ".join(secondary))
    return _draw_banner(output, lines)


def annotate_no_person(image_rgb: np.ndarray, *, frame_index: int | None = None) -> np.ndarray:
    suffix = f" | frame {frame_index}" if frame_index is not None else ""
    return _draw_banner(
        image_rgb,
        ["NO PERSON DETECTED", f"Prediction withheld{suffix}"],
        accent=(255, 120, 100),
    )


def annotate_frame(
    image_rgb: np.ndarray,
    *,
    keypoints: np.ndarray | None,
    bbox: np.ndarray | None = None,
    top1: str | None = None,
    confidence: float | None = None,
    fps: float | None = None,
    status: str | None = None,
    frame_index: int | None = None,
    confidence_threshold: float = 0.25,
) -> np.ndarray:
    output = image_rgb
    if keypoints is not None:
        output = draw_pose(
            output,
            keypoints,
            bbox,
            confidence_threshold=confidence_threshold,
        )
    return annotate_prediction(
        output,
        top1=top1,
        confidence=confidence,
        fps=fps,
        status=status,
        frame_index=frame_index,
    )


def to_bgr(image_rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)


def to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
