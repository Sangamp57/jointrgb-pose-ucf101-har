"""End-to-end, resumable UCF101 preprocessing orchestrator.

Stages:
  splits   -> official train/test + validation manifests
  frames   -> shared per-video JPEG caches
  pose     -> shared YOLOv8 pose caches
  manifest -> processed split manifests and dataset index
  all      -> all stages

Caches are keyed by video, so the same video is never extracted again merely
because it belongs to another official split.
"""

from __future__ import annotations

import argparse
import csv
import logging
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Sequence

from utils.config import load_config, path_for, selected_class_names
from utils.helpers import ensure_dir, save_json, utc_now_iso
from utils.logger import setup_logger

from .create_splits import _dataset_root, create_official_split
from .extract_frames import cache_video_frames
from .extract_pose import PoseExtractor, cache_video_pose
from .feature_cache import (
    cache_stats,
    frame_cache_path,
    is_valid_frames_cache,
    is_valid_pose_cache,
    pose_cache_path,
    split_manifest_dir,
)

STAGES = {"splits", "frames", "pose", "manifest", "all"}


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _collect_videos(
    config: Mapping[str, Any],
    splits: Sequence[int],
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    split_meta = {}
    unique: dict[str, dict[str, Any]] = {}
    for split in splits:
        split_dir = split_manifest_dir(config, split)
        metadata_path = split_dir / "split.json"
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Split metadata not found: {metadata_path}. Run the splits stage first."
            )
        import json

        with open(metadata_path, "r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        split_meta[split] = metadata
        for subset in ("train", "validation", "test"):
            manifest_path = split_dir / f"{subset}.csv"
            if not manifest_path.exists():
                raise FileNotFoundError(f"Missing manifest: {manifest_path}")
            for row in _read_csv(manifest_path):
                unique.setdefault(row["video_id"], row)
    return [unique[key] for key in sorted(unique)], split_meta


def _source_for_row(config: Mapping[str, Any], dataset_root: Path, row: Mapping[str, Any]) -> Path:
    source = Path(row.get("source_path") or "")
    if source.is_absolute():
        return source
    relative = row.get("relative_path")
    if relative:
        return dataset_root / relative
    return dataset_root / source


def _run_frames(
    rows: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    dataset_root: Path,
    *,
    force: bool,
    workers: int,
    logger: logging.Logger,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    if int(workers) <= 1:
        for index, row in enumerate(rows, start=1):
            results.append(
                cache_video_frames(
                    _source_for_row(config, dataset_root, row),
                    row["class_name"],
                    row["video_id"],
                    config,
                    force=force,
                    logger=logger,
                )
            )
            if index % 50 == 0 or index == len(rows):
                logger.info("Frame cache progress: %d/%d", index, len(rows))
        return results
    with ThreadPoolExecutor(max_workers=int(workers)) as executor:
        futures = {
            executor.submit(
                cache_video_frames,
                _source_for_row(config, dataset_root, row),
                row["class_name"],
                row["video_id"],
                config,
                force=force,
                logger=logger,
            ): row
            for row in rows
        }
        for index, future in enumerate(as_completed(futures), start=1):
            row = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:  # noqa: BLE001
                logger.warning("Frame worker failed for %s: %s", row["video_id"], exc)
                results.append({"status": "failed", "video_id": row["video_id"], "error": str(exc)})
            if index % 50 == 0 or index == len(rows):
                logger.info("Frame cache progress: %d/%d", index, len(rows))
    return results


def _run_poses(
    rows: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    *,
    force: bool,
    logger: logging.Logger,
) -> list[dict[str, Any]]:
    extractor = PoseExtractor(
        model=str(config["pose"].get("model", "yolov8n-pose.pt")),
        device=str(config["pose"].get("device", "auto")),
        conf=float(config["pose"].get("conf", 0.25)),
        iou=float(config["pose"].get("iou", 0.5)),
        select=str(config["pose"].get("select", "largest")),
        min_keypoint_confidence=float(config["pose"].get("min_keypoint_confidence", 0.0)),
        batch_size=int(config["preprocessing"].get("yolo_batch_size", 16)),
    )
    results = []
    for index, row in enumerate(rows, start=1):
        class_name = row["class_name"]
        video_id = row["video_id"]
        result = cache_video_pose(
            frame_cache_path(config, class_name, video_id),
            pose_cache_path(config, class_name, video_id),
            video_id=video_id,
            source_path=str(row.get("source_path", "")),
            config=config,
            extractor=extractor,
            force=force,
            logger=logger,
        )
        results.append(result)
        if index % 25 == 0 or index == len(rows):
            logger.info("Pose cache progress: %d/%d", index, len(rows))
    return results


def _copy_processed_manifests(
    config: Mapping[str, Any],
    splits: Sequence[int],
    split_meta: Mapping[int, Mapping[str, Any]],
    unique_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    processed_root = path_for(config, "paths.processed_root")
    index_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {"splits": {}}
    for split in splits:
        split_dir = split_manifest_dir(config, split)
        target_dir = ensure_dir(processed_root / f"split_{int(split)}")
        processed_manifests = {}
        for subset in ("train", "validation", "test"):
            source = split_dir / f"{subset}.csv"
            target = target_dir / f"{subset}.csv"
            shutil.copy2(source, target)
            processed_manifests[subset] = target.as_posix()
        metadata = dict(split_meta[split])
        metadata.update(
            {
                "processed_at": utc_now_iso(),
                "processed_manifests": processed_manifests,
                "cache_roots": {
                    "frames": (path_for(config, "paths.processed_root") / "frames").as_posix(),
                    "poses": (path_for(config, "paths.processed_root") / "poses").as_posix(),
                },
            }
        )
        save_json(target_dir / "dataset.json", metadata)
        summary["splits"][split] = {
            "counts": metadata.get("counts", {}),
            "manifests": processed_manifests,
        }
    # One row per unique video, annotated with the official splits it occurs in.
    split_membership: dict[str, list[int]] = {}
    for split in splits:
        for subset in ("train", "validation", "test"):
            for row in _read_csv(split_manifest_dir(config, split) / f"{subset}.csv"):
                split_membership.setdefault(row["video_id"], []).append(int(split))
    expected_frames = int(config["data"]["num_frames"])
    image_size = int(config["data"]["image_size"])
    for row in unique_rows:
        class_name = row["class_name"]
        video_id = row["video_id"]
        index_rows.append(
            {
                "video_id": video_id,
                "class_name": class_name,
                "label": row.get("label", ""),
                "relative_path": row.get("relative_path", ""),
                "frame_cache": frame_cache_path(config, class_name, video_id).as_posix(),
                "pose_cache": pose_cache_path(config, class_name, video_id).as_posix(),
                "frames_valid": int(
                    is_valid_frames_cache(
                        frame_cache_path(config, class_name, video_id),
                        expected_frames=expected_frames,
                        image_size=image_size,
                    )
                ),
                "pose_valid": int(
                    is_valid_pose_cache(
                        pose_cache_path(config, class_name, video_id),
                        expected_frames=expected_frames,
                    )
                ),
                "splits": ",".join(str(s) for s in sorted(set(split_membership.get(video_id, [])))),
            }
        )
    index_path = processed_root / "dataset_index.csv"
    ensure_dir(index_path.parent)
    with open(index_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(index_rows[0].keys()) if index_rows else ["video_id"])
        writer.writeheader()
        writer.writerows(index_rows)
    summary["dataset_index"] = index_path.as_posix()
    summary["cache_stats"] = cache_stats(config)
    summary["unique_videos"] = len(unique_rows)
    return summary


def prepare(
    config: Mapping[str, Any],
    *,
    split: str | int = "all",
    stages: Sequence[str] = ("all",),
    download_splits: bool = False,
    force: bool = False,
    workers: int = 1,
    limit: int | None = None,
    classes: Sequence[str] | None = None,
    max_videos_per_class: int | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    logger = logger or logging.getLogger(__name__)
    stage_set = set(stages)
    if "all" in stage_set:
        stage_set = {"splits", "frames", "pose", "manifest"}
    unknown = stage_set - {"splits", "frames", "pose", "manifest"}
    if unknown:
        raise ValueError(f"Unknown stages: {sorted(unknown)}")
    if str(split).lower() == "all":
        splits = [int(value) for value in config["dataset"].get("splits", [1, 2, 3])]
    else:
        splits = [int(split)]
    selected = list(classes) if classes else selected_class_names(config)

    if "splits" in stage_set:
        for split_index in splits:
            create_official_split(
                config,
                split_index,
                download=download_splits,
                force=force,
                max_videos_per_class=max_videos_per_class,
                subset_classes=selected,
                logger=logger,
            )
    split_meta = {}
    for split_index in splits:
        metadata_path = split_manifest_dir(config, split_index) / "split.json"
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Missing split metadata {metadata_path}. Include the 'splits' stage first."
            )
        import json

        with open(metadata_path, "r", encoding="utf-8") as handle:
            split_meta[split_index] = json.load(handle)

    unique_rows, _ = _collect_videos(config, splits)
    if limit is not None:
        logger.warning(
            "--limit only limits cache extraction; split manifests remain unchanged. "
            "Use --max-videos-per-class for a trainable development subset."
        )
        unique_rows = unique_rows[: int(limit)]
    dataset_root = _dataset_root(config)
    logger.info(
        "Preparing %d unique videos across official split(s) %s",
        len(unique_rows),
        ", ".join(str(s) for s in splits),
    )

    frame_results: list[dict[str, Any]] = []
    pose_results: list[dict[str, Any]] = []
    if "frames" in stage_set:
        frame_results = _run_frames(
            unique_rows,
            config,
            dataset_root,
            force=force,
            workers=workers,
            logger=logger,
        )
    if "pose" in stage_set:
        pose_results = _run_poses(unique_rows, config, force=force, logger=logger)

    if "manifest" in stage_set or "all" in stages:
        summary = _copy_processed_manifests(config, splits, split_meta, unique_rows)
    else:
        summary = {"splits": {str(s): {"counts": split_meta[s].get("counts", {})} for s in splits}}

    frame_failures = [r for r in frame_results if r.get("status") == "failed"]
    pose_failures = [r for r in pose_results if r.get("status") == "failed"]
    if "frames" in stage_set and frame_failures:
        logger.warning("%d frame cache failures", len(frame_failures))
    if "pose" in stage_set and pose_failures:
        logger.warning("%d pose cache failures", len(pose_failures))
    summary.update(
        {
            "created_at": utc_now_iso(),
            "official_splits": splits,
            "classes": selected,
            "num_classes": len(selected),
            "unique_videos": len(unique_rows),
            "stages": sorted(stage_set),
            "frame_results": {
                "counts": dict(_count_statuses(frame_results)),
                "failures": frame_failures,
            },
            "pose_results": {
                "counts": dict(_count_statuses(pose_results)),
                "failures": pose_failures,
            },
            "cache_stats": cache_stats(config),
        }
    )
    output = path_for(config, "paths.outputs_root") / "preprocessing" / "prepare_summary.json"
    save_json(output, summary)
    summary["summary_path"] = str(output)
    return summary


def _count_statuses(results: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for result in results:
        status = str(result.get("status", "unknown"))
        counts[status] = counts.get(status, 0) + 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare UCF101 frame and pose caches.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--split", default="all", help="1, 2, 3 or all")
    parser.add_argument("--stage", default="all", choices=sorted(STAGES))
    parser.add_argument("--download-splits", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="Limit unique videos (debug only).")
    parser.add_argument("--classes", nargs="+", default=None)
    parser.add_argument("--max-videos-per-class", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--yolo-batch-size", type=int, default=None)
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.device:
        config["pose"]["device"] = args.device
    if args.yolo_batch_size:
        config["preprocessing"]["yolo_batch_size"] = args.yolo_batch_size
    logger = setup_logger("prepare_dataset", args.log_file)
    summary = prepare(
        config,
        split=args.split,
        stages=[args.stage],
        download_splits=args.download_splits,
        force=args.force,
        workers=args.workers,
        limit=args.limit,
        classes=args.classes,
        max_videos_per_class=args.max_videos_per_class,
        logger=logger,
    )
    failures = (
        summary.get("frame_results", {}).get("counts", {}).get("failed", 0)
        + summary.get("pose_results", {}).get("counts", {}).get("failed", 0)
    )
    logger.info("Preparation complete. Summary: %s", summary.get("summary_path"))
    raise SystemExit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
