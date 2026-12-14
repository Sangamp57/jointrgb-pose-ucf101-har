"""Create UCF101 official train/test splits plus a training-only validation set.

The official test list is never used for training, validation, model selection
or threshold tuning. Validation is carved from the official training list,
preferably by UCF101 group id (``gXX``) to reduce near-duplicate leakage.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import random
import re
import ssl
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from utils.config import load_config, path_for, selected_class_names
from utils.helpers import ensure_dir, save_json, utc_now_iso

from .feature_cache import frame_cache_path, pose_cache_path

SPLIT_SUBSETS = ("train", "validation", "test")
GROUP_PATTERN = re.compile(r"_g(\d+)_c\d+", re.IGNORECASE)


class SplitError(RuntimeError):
    """Raised when official split files or videos are incomplete."""


def _dataset_root(config: Mapping[str, Any]) -> Path:
    root = path_for(config, "paths.ucf101_root")
    if root is None:
        raise SplitError("paths.ucf101_root is not configured.")
    candidates = [root, root / "UCF-101", root.parent / "UCF-101"]
    for candidate in candidates:
        if candidate.exists():
            class_dirs = [p for p in candidate.iterdir() if p.is_dir()]
            if class_dirs:
                return candidate
    raise SplitError(
        f"Could not find UCF101 class directories under {root}. "
        "Set paths.ucf101_root to the folder containing ApplyEyeMakeup, Archery, ..."
    )


def _split_name(config: Mapping[str, Any], split: int, kind: str) -> str:
    templates = config.get("dataset", {}).get("split_files", {}) or {}
    default = "{kind}list{split:02d}.txt"
    template = str(templates.get(kind, default))
    try:
        return template.format(kind=kind, split=int(split))
    except (KeyError, ValueError) as exc:
        raise SplitError(f"Invalid dataset.split_files.{kind} template: {template!r}") from exc


def _find_split_file(config: Mapping[str, Any], filename: str) -> Path | None:
    root = path_for(config, "paths.splits_root")
    project_root = Path(__file__).resolve().parents[1]
    candidates = [
        root / "official" / filename,
        project_root / "config" / "official_splits" / filename,
        root / filename,
        root.parent / filename,
        path_for(config, "paths.ucf101_root") / filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    for candidate in root.rglob(filename):
        if candidate.is_file():
            return candidate
    return None


def download_official_splits(config: Mapping[str, Any], logger: logging.Logger | None = None) -> Path:
    logger = logger or logging.getLogger(__name__)
    root = ensure_dir(path_for(config, "paths.splits_root") / "official")
    url = str(config["dataset"].get("official_splits_archive", ""))
    if not url:
        raise SplitError("No official split archive URL configured.")
    archive = root / "UCF101TrainTestSplits.zip"
    if not archive.exists():
        logger.info("Downloading official splits from %s", url)
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 JointRGB-Pose"})
        try:
            try:
                import certifi

                ssl_context = ssl.create_default_context(cafile=certifi.where())
            except ImportError:
                ssl_context = ssl.create_default_context()
            with urllib.request.urlopen(
                request, timeout=120, context=ssl_context
            ) as response, open(archive, "wb") as handle:
                handle.write(response.read())
        except Exception as exc:  # noqa: BLE001
            try:
                archive.unlink(missing_ok=True)
            except OSError:
                pass
            raise SplitError(
                f"Could not download official splits from {url}. Download "
                "UCF101TrainTestSplits-RecognitionTask.zip manually and place the .txt files in "
                f"{root}."
            ) from exc
    try:
        with zipfile.ZipFile(archive) as bundle:
            names = [name for name in bundle.namelist() if name.lower().endswith(".txt")]
            if not names:
                raise SplitError(f"No .txt files found in {archive}.")
            for name in names:
                target = root / Path(name).name
                if not target.exists():
                    with bundle.open(name) as source, open(target, "wb") as destination:
                        destination.write(source.read())
    except zipfile.BadZipFile as exc:
        raise SplitError(
            f"{archive} is not a valid ZIP. Extract the official split txt files manually into {root}."
        ) from exc
    logger.info("Official split files are available in %s", root)
    return root


def ensure_split_files(
    config: Mapping[str, Any],
    split: int,
    *,
    download: bool = False,
    logger: logging.Logger | None = None,
) -> tuple[Path, Path]:
    train_name = _split_name(config, split, "train")
    test_name = _split_name(config, split, "test")
    train = _find_split_file(config, train_name)
    test = _find_split_file(config, test_name)
    if train is not None and test is not None:
        return train, test
    if download:
        download_official_splits(config, logger=logger)
        train = _find_split_file(config, train_name)
        test = _find_split_file(config, test_name)
    if train is None or test is None:
        raise SplitError(
            f"Official split files {train_name}/{test_name} were not found. "
            "Run with --download or download the official recognition split archive from "
            "https://www.crcv.ucf.edu/data/UCF101.php and place the .txt files in "
            f"{path_for(config, 'paths.splits_root') / 'official'}."
        )
    return train, test


def _parse_list(
    path: Path,
    dataset_root: Path,
    known_classes: set[str],
    selected_classes: set[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    missing: list[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            token = line.split()[0].replace("\\", "/")
            relative = Path(token)
            class_name = relative.parent.name
            video_id = relative.stem
            if not video_id or not class_name:
                raise SplitError(f"Malformed line {line_number} in {path}: {line!r}")
            if class_name not in known_classes:
                raise SplitError(
                    f"Class {class_name!r} from {path} is not in classes.json."
                )
            if class_name not in selected_classes:
                continue
            if video_id in seen:
                continue
            seen.add(video_id)
            source = dataset_root / class_name / relative.name
            if not source.exists():
                missing.append(str(source))
                continue
            rows.append(
                {
                    "video_id": video_id,
                    "class_name": class_name,
                    "relative_path": f"{class_name}/{relative.name}",
                    "source_path": f"{class_name}/{relative.name}",
                }
            )
    if missing:
        preview = "\n".join(missing[:10])
        raise SplitError(
            f"{len(missing)} videos listed in {path} are missing under {dataset_root}. "
            f"First missing entries:\n{preview}"
        )
    if not rows:
        raise SplitError(f"No videos parsed from {path}.")
    return rows


def _group_id(video_id: str) -> str | None:
    match = GROUP_PATTERN.search(video_id)
    return f"g{int(match.group(1)):02d}" if match else None


def _filter_limit(
    rows: Sequence[dict[str, Any]],
    limit: int | None,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if limit is None:
        return list(rows)
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_class[row["class_name"]].append(row)
    selected: list[dict[str, Any]] = []
    for class_name in sorted(by_class):
        items = sorted(by_class[class_name], key=lambda r: r["video_id"])
        rng.shuffle(items)
        selected.extend(items[: max(0, int(limit))])
    return selected


def _validation_video_split(
    rows: Sequence[dict[str, Any]], ratio: float, rng: random.Random
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_class[row["class_name"]].append(row)
    train: list[dict[str, Any]] = []
    validation: list[dict[str, Any]] = []
    for class_name in sorted(by_class):
        items = sorted(by_class[class_name], key=lambda r: r["video_id"])
        rng.shuffle(items)
        count = len(items)
        if count <= 1:
            train.extend(items)
            continue
        val_count = max(1, min(count - 1, int(round(count * ratio))))
        validation.extend(items[:val_count])
        train.extend(items[val_count:])
    return train, validation


def _validation_group_split(
    rows: Sequence[dict[str, Any]], ratio: float, rng: random.Random
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_class[row["class_name"]].append(row)
    train: list[dict[str, Any]] = []
    validation: list[dict[str, Any]] = []
    for class_name in sorted(by_class):
        items = sorted(by_class[class_name], key=lambda r: r["video_id"])
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in items:
            group = _group_id(row["video_id"])
            groups[group or f"ungrouped_{row['video_id']}"].append(row)
        count = len(items)
        if count <= 1 or len(groups) <= 1:
            sub_train, sub_val = _validation_video_split(items, ratio, rng)
            train.extend(sub_train)
            validation.extend(sub_val)
            continue
        target = max(1, min(count - 1, int(round(count * ratio))))
        group_keys = sorted(groups)
        rng.shuffle(group_keys)
        chosen: list[str] = []
        chosen_count = 0
        for key in group_keys:
            if chosen_count >= target:
                break
            if chosen_count and chosen_count + len(groups[key]) > count - 1:
                continue
            chosen.append(key)
            chosen_count += len(groups[key])
        if not chosen:
            chosen = [group_keys[0]]
        chosen_set = set(chosen)
        for key in group_keys:
            if key in chosen_set:
                validation.extend(groups[key])
            else:
                train.extend(groups[key])
    return train, validation


def build_validation(
    train_rows: Sequence[dict[str, Any]],
    ratio: float,
    strategy: str,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(int(seed))
    if strategy == "group":
        return _validation_group_split(train_rows, ratio, rng)
    if strategy == "video":
        return _validation_video_split(train_rows, ratio, rng)
    raise SplitError(f"Unknown validation strategy: {strategy!r}")


def _portable_cache_path(path: Path, project_root: Path) -> str:
    try:
        return path.relative_to(project_root).as_posix()
    except ValueError:
        return path.as_posix()


def _manifest_rows(
    rows: Sequence[dict[str, Any]],
    subset: str,
    class_to_label: Mapping[str, int],
    config: Mapping[str, Any],
    project_root: Path,
) -> list[dict[str, Any]]:
    manifest = []
    for row in sorted(rows, key=lambda r: r["video_id"]):
        class_name = row["class_name"]
        manifest.append(
            {
                "video_id": row["video_id"],
                "class_name": class_name,
                "label": class_to_label[class_name],
                "split": subset,
                "relative_path": row["relative_path"],
                "source_path": row["source_path"],
                "frame_cache": _portable_cache_path(
                    frame_cache_path(config, class_name, row["video_id"]), project_root
                ),
                "pose_cache": _portable_cache_path(
                    pose_cache_path(config, class_name, row["video_id"]), project_root
                ),
            }
        )
    return manifest


def _write_manifest(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    ensure_dir(path.parent)
    fieldnames = [
        "video_id",
        "class_name",
        "label",
        "split",
        "relative_path",
        "source_path",
        "frame_cache",
        "pose_cache",
    ]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_official_split(
    config: Mapping[str, Any],
    split: int,
    *,
    download: bool = False,
    force: bool = False,
    max_videos_per_class: int | None = None,
    subset_classes: Sequence[str] | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Create train/validation/test manifests for one official split."""
    logger = logger or logging.getLogger(__name__)
    if int(split) not in {1, 2, 3}:
        raise SplitError("UCF101 official split must be 1, 2 or 3.")
    dataset_root = _dataset_root(config)
    all_classes = selected_class_names(config)
    classes = list(subset_classes) if subset_classes else all_classes
    unknown = sorted(set(classes) - set(all_classes))
    if unknown:
        raise SplitError(f"Unknown classes: {unknown}")
    class_order = [c for c in all_classes if c in set(classes)]
    class_to_label = {name: index for index, name in enumerate(class_order)}

    train_file, test_file = ensure_split_files(config, split, download=download, logger=logger)
    known_classes = set(all_classes)
    selected_set = set(class_to_label)
    train_rows = _parse_list(train_file, dataset_root, known_classes, selected_set)
    test_rows = _parse_list(test_file, dataset_root, known_classes, selected_set)
    if not train_rows or not test_rows:
        raise SplitError(f"Split {split} has no videos for the selected classes.")

    limit = max_videos_per_class
    if limit is None:
        configured = config["data"].get("max_videos_per_class")
        limit = int(configured) if configured is not None else None
    if limit:
        train_rows = _filter_limit(train_rows, limit, random.Random(int(config["project"]["seed"]) + split))
        test_rows = _filter_limit(test_rows, limit, random.Random(int(config["project"]["seed"]) + 100 + split))

    val_ratio = float(config["dataset"]["val_ratio"])
    strategy = str(config["dataset"]["val_strategy"])
    val_seed = int(config["project"]["seed"]) + split * 1000
    train_rows, val_rows = build_validation(train_rows, val_ratio, strategy, val_seed)

    train_ids = {r["video_id"] for r in train_rows}
    val_ids = {r["video_id"] for r in val_rows}
    test_ids = {r["video_id"] for r in test_rows}
    overlap_train_val = train_ids & val_ids
    overlap_train_test = train_ids & test_ids
    overlap_val_test = val_ids & test_ids
    if overlap_train_val or overlap_train_test or overlap_val_test:
        raise SplitError(
            "Data leakage detected: "
            f"train/val={len(overlap_train_val)}, train/test={len(overlap_train_test)}, "
            f"val/test={len(overlap_val_test)}."
        )

    split_dir = ensure_dir(path_for(config, "paths.splits_root") / f"split_{int(split)}")
    project_root = Path(__file__).resolve().parents[1]
    manifests = {}
    for subset, rows in (("train", train_rows), ("validation", val_rows), ("test", test_rows)):
        manifest_path = split_dir / f"{subset}.csv"
        manifest = _manifest_rows(rows, subset, class_to_label, config, project_root)
        _write_manifest(manifest_path, manifest)
        manifests[subset] = str(manifest_path)

    counts = {"train": len(train_rows), "validation": len(val_rows), "test": len(test_rows)}
    class_counts = {
        "train": dict(sorted(Counter(r["class_name"] for r in train_rows).items())),
        "validation": dict(sorted(Counter(r["class_name"] for r in val_rows).items())),
        "test": dict(sorted(Counter(r["class_name"] for r in test_rows).items())),
    }
    metadata = {
        "dataset": "UCF101",
        "official_split": int(split),
        "created_at": utc_now_iso(),
        "classes": class_order,
        "num_classes": len(class_order),
        "full_ucf101_classes": len(all_classes) == 101,
        "counts": counts,
        "class_counts": class_counts,
        "val_ratio": val_ratio,
        "val_strategy": strategy,
        "max_videos_per_class": limit,
        "manifests": manifests,
        "split_files": {
            "train": str(train_file),
            "test": str(test_file),
            "train_sha256": _hash_file(train_file),
            "test_sha256": _hash_file(test_file),
        },
        "protocol": "Official train/test lists; validation is carved only from the official training list.",
    }
    metadata_path = split_dir / "split.json"
    save_json(metadata_path, metadata)
    logger.info(
        "Split %d: train=%d validation=%d test=%d classes=%d",
        split,
        counts["train"],
        counts["validation"],
        counts["test"],
        len(class_order),
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Create UCF101 official split manifests.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--split", default="all", help="1, 2, 3 or all")
    parser.add_argument("--download", action="store_true", help="Download official split txt files.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-videos-per-class", type=int, default=None)
    parser.add_argument("--classes", nargs="+", default=None, help="Optional class subset.")
    args = parser.parse_args()
    config = load_config(args.config)
    logger = logging.getLogger("create_splits")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    splits = [1, 2, 3] if str(args.split).lower() == "all" else [int(args.split)]
    for split in splits:
        create_official_split(
            config,
            split,
            download=args.download,
            force=args.force,
            max_videos_per_class=args.max_videos_per_class,
            subset_classes=args.classes,
            logger=logger,
        )


if __name__ == "__main__":
    main()
