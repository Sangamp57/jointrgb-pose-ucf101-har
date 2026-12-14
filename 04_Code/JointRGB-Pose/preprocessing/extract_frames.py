"""Decode uniformly sampled RGB frames and write resumable JPEG caches."""

from __future__ import annotations

import argparse
import csv
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from utils.config import load_config, path_for
from utils.helpers import save_json
from utils.logger import setup_logger
from utils.video import VideoError, decode_frames, probe_video, sample_uniform_indices

from .feature_cache import frame_cache_path, is_valid_frames_cache, save_frames_cache


def _pad_to_length(
    frames: list[np.ndarray], indices: list[int], count: int
) -> tuple[list[np.ndarray], list[int]]:
    if not frames:
        raise VideoError("No frames decoded.")
    while len(frames) < count:
        frames.append(frames[-1])
        indices.append(indices[-1])
    return frames[:count], indices[:count]


def extract_video_frames(
    video_path: str | Path,
    num_frames: int = 16,
    image_size: int = 224,
) -> tuple[list[np.ndarray], list[int], Any]:
    info = probe_video(video_path)
    indices = sample_uniform_indices(info.frame_count, num_frames)
    frames, found = decode_frames(
        video_path,
        indices=indices.tolist(),
        resize=(int(image_size), int(image_size)),
        rgb=True,
    )
    frames, found = _pad_to_length(frames, found, int(num_frames))
    return frames, found, info


def cache_video_frames(
    video_path: str | Path,
    class_name: str,
    video_id: str,
    config: Mapping[str, Any],
    *,
    force: bool = False,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    logger = logger or logging.getLogger(__name__)
    output_path = frame_cache_path(config, class_name, video_id)
    num_frames = int(config["data"]["num_frames"])
    image_size = int(config["data"]["image_size"])
    if not force and is_valid_frames_cache(
        output_path,
        expected_frames=num_frames,
        image_size=image_size,
    ):
        return {"status": "cached", "video_id": video_id, "path": str(output_path)}
    quality = int(config["data"].get("jpeg_quality", 92))
    try:
        frames, indices, info = extract_video_frames(video_path, num_frames, image_size)
        save_frames_cache(
            output_path,
            frames,
            video_id=video_id,
            source_path=str(video_path),
            sampled_indices=indices,
            orig_fps=info.fps,
            orig_frame_count=info.frame_count,
            jpeg_quality=quality,
        )
    except Exception as exc:  # noqa: BLE001 - corrupted videos must not stop a batch
        logger.warning("Frame extraction failed for %s: %s", video_path, exc)
        return {"status": "failed", "video_id": video_id, "error": str(exc), "source": str(video_path)}
    logger.debug("Cached frames for %s", video_id)
    return {
        "status": "created",
        "video_id": video_id,
        "path": str(output_path),
        "num_frames": num_frames,
        "sampled_indices": indices,
    }


def _read_manifest(manifest: str | Path) -> list[dict[str, Any]]:
    with open(manifest, "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Manifest is empty: {manifest}")
    return rows


def cache_manifest_frames(
    manifest: str | Path,
    config: Mapping[str, Any],
    *,
    force: bool = False,
    workers: int = 1,
    limit: int | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    logger = logger or logging.getLogger(__name__)
    rows = _read_manifest(manifest)
    if limit is not None:
        rows = rows[: int(limit)]
    tasks: dict[str, tuple[dict[str, Any], Path]] = {}
    for row in rows:
        video_id = row["video_id"]
        tasks[video_id] = (row, _resolve_source(config, row))

    results: list[dict[str, Any]] = []
    if int(workers) <= 1:
        for index, (video_id, (row, source)) in enumerate(tasks.items(), start=1):
            result = cache_video_frames(
                source, row["class_name"], video_id, config, force=force, logger=logger
            )
            results.append(result)
            if index % 25 == 0 or index == len(tasks):
                logger.info("Frame cache progress: %d/%d", index, len(tasks))
    else:
        with ThreadPoolExecutor(max_workers=int(workers)) as executor:
            future_map = {
                executor.submit(
                    cache_video_frames,
                    source,
                    row["class_name"],
                    video_id,
                    config,
                    force=force,
                    logger=logger,
                ): video_id
                for video_id, (row, source) in tasks.items()
            }
            for index, future in enumerate(as_completed(future_map), start=1):
                video_id = future_map[future]
                try:
                    results.append(future.result())
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Worker failed for %s: %s", video_id, exc)
                    results.append({"status": "failed", "video_id": video_id, "error": str(exc)})
                if index % 25 == 0 or index == len(tasks):
                    logger.info("Frame cache progress: %d/%d", index, len(tasks))
    summary = _summarize(results)
    summary["manifest"] = str(manifest)
    logger.info("Frame cache: %s", summary)
    return summary


def _summarize(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    failures = []
    for result in results:
        status = str(result.get("status", "unknown"))
        counts[status] = counts.get(status, 0) + 1
        if status == "failed":
            failures.append(result)
    return {"counts": counts, "total": len(results), "failures": failures}


def _resolve_source(config: Mapping[str, Any], row: Mapping[str, Any]) -> Path:
    source = Path(row.get("source_path") or "")
    if source.is_absolute():
        return source
    relative = row.get("relative_path") or ""
    return path_for(config, "paths.ucf101_root") / relative


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract RGB frame caches for UCF101.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--manifest", required=True, help="Split manifest CSV (one split).")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    logger = setup_logger("extract_frames", args.log_file)
    summary = cache_manifest_frames(
        args.manifest,
        config,
        force=args.force,
        workers=args.workers,
        limit=args.limit,
        logger=logger,
    )
    if summary.get("failures"):
        failures_path = path_for(config, "paths.outputs_root") / "preprocessing" / "frame_failures.json"
        save_json(failures_path, summary)
    raise SystemExit(0 if summary["counts"].get("failed", 0) == 0 else 1)


if __name__ == "__main__":
    main()
