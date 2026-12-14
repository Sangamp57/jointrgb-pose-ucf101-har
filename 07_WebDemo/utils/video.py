"""OpenCV video IO, uniform frame sampling and browser-friendly encoding."""

from __future__ import annotations

import itertools
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np


class VideoError(RuntimeError):
    """Raised when a video cannot be opened or decoded."""


@dataclass(frozen=True)
class VideoInfo:
    path: str
    fps: float
    frame_count: int
    width: int
    height: int
    duration_s: float

    def to_dict(self) -> dict:
        return asdict(self)


def probe_video(path: str | Path) -> VideoInfo:
    path = Path(path)
    if not path.exists():
        raise VideoError(f"Video not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError(f"OpenCV could not open video: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if not np.isfinite(fps) or fps <= 0 or fps > 240:
        fps = 30.0
    if frame_count <= 0:
        frame_count = _count_frames(path)
    if width <= 0 or height <= 0:
        raise VideoError(f"Invalid video dimensions for {path}: {width}x{height}")
    if frame_count <= 0:
        raise VideoError(f"Video has no decodable frames: {path}")
    return VideoInfo(
        path=str(path),
        fps=float(fps),
        frame_count=int(frame_count),
        width=int(width),
        height=int(height),
        duration_s=float(frame_count / fps),
    )


def _count_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return 0
    count = 0
    try:
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            count += 1
    finally:
        cap.release()
    return count


def sample_uniform_indices(total_frames: int, count: int) -> np.ndarray:
    if total_frames <= 0:
        raise ValueError("total_frames must be positive.")
    if count <= 0:
        raise ValueError("count must be positive.")
    indices = np.linspace(0, max(total_frames - 1, 0), num=count)
    return np.clip(np.rint(indices).astype(np.int64), 0, max(total_frames - 1, 0))


def sliding_window_starts(total_frames: int, window: int, stride: int) -> list[int]:
    if total_frames <= 0 or window <= 0 or stride <= 0:
        return []
    if total_frames <= window:
        return [0]
    starts = list(range(0, total_frames - window + 1, stride))
    last = total_frames - window
    if starts[-1] != last:
        starts.append(last)
    return starts


def _resize_frame(frame: np.ndarray, resize: tuple[int, int] | None) -> np.ndarray:
    if resize is None:
        return frame
    width, height = int(resize[0]), int(resize[1])
    if frame.shape[1] == width and frame.shape[0] == height:
        return frame
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)


def decode_frames(
    path: str | Path,
    indices: Sequence[int] | None = None,
    max_frames: int | None = None,
    resize: tuple[int, int] | None = None,
    rgb: bool = True,
) -> tuple[list[np.ndarray], list[int]]:
    """Decode selected frames.

    Returns ``(frames, indices)``. If *indices* is None all frames are read,
    or a uniform subset of *max_frames* when the video is longer.
    """
    info = probe_video(path)
    if indices is None:
        if max_frames is not None and info.frame_count > int(max_frames):
            selected = sample_uniform_indices(info.frame_count, int(max_frames)).tolist()
        else:
            selected = list(range(info.frame_count))
    else:
        selected = [int(i) for i in indices]
    if not selected:
        raise VideoError("No frame indices requested.")
    selected = [min(max(i, 0), info.frame_count - 1) for i in selected]
    unique = sorted(set(selected))
    decoded: dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError(f"OpenCV could not open video: {path}")
    try:
        # Fast path: one seek per requested frame.
        for index in unique:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(index))
            ok, frame = cap.read()
            if ok and frame is not None and frame.size:
                decoded[index] = frame

        # Some codecs do not seek reliably. Decode sequentially for gaps.
        missing = [index for index in unique if index not in decoded]
        if missing:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
            limit = max(missing)
            current = 0
            while current <= limit:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if current in missing and frame.size:
                    decoded[current] = frame
                current += 1
    finally:
        cap.release()

    frames: list[np.ndarray] = []
    found_indices: list[int] = []
    for index in selected:
        frame = decoded.get(index)
        if frame is None:
            continue
        frame = _resize_frame(frame, resize)
        if rgb:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
        found_indices.append(index)
    if not frames:
        raise VideoError(f"No frames could be decoded from {path}.")
    return frames, found_indices


def decode_all_frames(
    path: str | Path,
    max_frames: int | None = None,
    resize: tuple[int, int] | None = None,
    rgb: bool = True,
) -> tuple[list[np.ndarray], list[int], VideoInfo]:
    """Decode all frames, optionally uniformly capped by *max_frames*."""
    info = probe_video(path)
    frames, indices = decode_frames(path, max_frames=max_frames, resize=resize, rgb=rgb)
    return frames, indices, info


def resize_frame(frame: np.ndarray, size: int | tuple[int, int]) -> np.ndarray:
    if isinstance(size, int):
        width = height = size
    else:
        width, height = int(size[0]), int(size[1])
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)


def encode_jpeg(frame_rgb: np.ndarray, quality: int = 92) -> bytes:
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR) if frame_rgb.ndim == 3 else frame_rgb
    ok, buffer = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise VideoError("JPEG encoding failed.")
    return bytes(buffer.tobytes())


def decode_jpeg(blob: bytes | np.ndarray) -> np.ndarray:
    array = np.frombuffer(blob, dtype=np.uint8) if isinstance(blob, (bytes, bytearray)) else np.asarray(blob, dtype=np.uint8)
    frame = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if frame is None:
        raise VideoError("JPEG decoding failed.")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def write_mp4(frames_bgr: Iterable[np.ndarray], path: str | Path, fps: float, fourcc: str = "mp4v") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = iter(frames_bgr)
    try:
        first = next(frames)
    except StopIteration as exc:
        raise VideoError("Cannot write an empty video.") from exc
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), float(fps), (width, height))
    if not writer.isOpened():
        raise VideoError(
            f"Could not open OpenCV video writer for {path}. "
            "Try installing FFmpeg or a codec-enabled OpenCV build."
        )
    count = 0
    try:
        for frame in itertools.chain([first], frames):
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
            writer.write(frame)
            count += 1
    finally:
        writer.release()
    if count == 0:
        raise VideoError("No frames written.")
    return path


def transcode_h264(source: str | Path, destination: str | Path | None = None) -> Path | None:
    """Transcode to H.264 for broad browser playback. Returns None if FFmpeg is absent."""
    source = Path(source)
    destination = Path(destination) if destination else source.with_name(f"{source.stem}_h264.mp4")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return None
    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(destination),
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0 or not destination.exists():
        return None
    return destination


def make_browser_friendly(path: str | Path) -> Path:
    """Try H.264; fall back to the original OpenCV MP4."""
    source = Path(path)
    converted = transcode_h264(source, source.with_name(f"{source.stem}_web.mp4"))
    return converted if converted is not None else source


def video_to_gif_frames(path: str | Path, count: int = 8, size: int = 320) -> list[np.ndarray]:
    frames, _ = decode_frames(path, max_frames=count, resize=(size, size), rgb=True)
    return frames
