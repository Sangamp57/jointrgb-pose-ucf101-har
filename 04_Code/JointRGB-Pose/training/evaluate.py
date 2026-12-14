"""Evaluate trained checkpoints on the official UCF101 test splits.

Only the official test manifest is used here. Training and model selection
never read this manifest.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from data.ucf101 import build_dataloader, load_split_metadata, read_manifest, resolve_cache_path
from training.checkpoint import build_model_from_checkpoint, load_checkpoint
from utils.config import load_config, path_for, validate_config
from utils.device import cuda_peak_memory_mb, reset_cuda_peak_memory, resolve_device
from utils.helpers import ensure_dir, save_json, utc_now_iso
from utils.logger import setup_logger
from utils.metrics import (
    average_metrics,
    compute_classification_metrics,
    metrics_summary_row,
    save_metrics_artifacts,
    top_k_accuracy,
)
from utils.plots import (
    plot_confusion_matrices,
    plot_metrics_bar,
    plot_model_comparison,
    plot_per_class_metrics,
    plot_training_curves,
)

LOGGER = logging.getLogger("evaluate")


def _test_manifest(config: Mapping[str, Any], split: int) -> tuple[dict[str, Any], Path]:
    metadata = load_split_metadata(config, split)
    processed = metadata.get("processed_manifests", {})
    root = path_for(config, "paths.processed_root") / f"split_{split}"
    value = processed.get("test")
    path = Path(value) if value else root / "test.csv"
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    if not path.exists():
        path = root / "test.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Test manifest not found for split {split}. Run preprocessing.prepare_dataset."
        )
    return metadata, path


def _checkpoint_for_split(args: argparse.Namespace, split: int) -> Path:
    if args.checkpoint:
        if str(args.split).lower() == "all":
            raise ValueError("--checkpoint cannot be combined with --split all; use --checkpoint-template.")
        return Path(args.checkpoint)
    if not args.experiment:
        raise ValueError("Provide --experiment (for checkpoint discovery) or --checkpoint.")
    template = args.checkpoint_template or str(
        path_for(load_config(args.config), "paths.checkpoints_root")
        / "{experiment}"
        / "split_{split}"
        / "best.pt"
    )
    return Path(template.format(experiment=args.experiment, split=split))


def _seed_from_checkpoint(payload: Mapping[str, Any]) -> int:
    try:
        return int(payload.get("config", {}).get("project", {}).get("seed", 42))
    except (TypeError, ValueError):
        return 42


@torch.no_grad()
def evaluate_checkpoint(
    config: Mapping[str, Any],
    checkpoint_path: str | Path,
    split: int,
    *,
    output_dir: str | Path | None = None,
    device_spec: str | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
    logger: logging.Logger = LOGGER,
) -> dict[str, Any]:
    split = int(split)
    checkpoint_path = Path(checkpoint_path)
    metadata, manifest_path = _test_manifest(config, split)
    classes = list(metadata.get("classes", []))
    if not classes:
        raise ValueError(f"Split {split} metadata has no class names.")
    payload = load_checkpoint(
        checkpoint_path,
        map_location="cpu",
        expected_classes=classes,
        expected_num_frames=int(config["data"]["num_frames"]),
        expected_image_size=int(config["data"]["image_size"]),
    )
    model_cfg = payload["model"]
    mode = str(model_cfg["mode"])
    device = resolve_device(device_spec or str(config["inference"].get("device", "auto")))
    model = build_model_from_checkpoint(payload, device=device)

    test_rows = read_manifest(manifest_path)
    missing_frames = sum(1 for row in test_rows if not resolve_cache_path(row["frame_cache"]).exists())
    missing_poses = sum(1 for row in test_rows if not resolve_cache_path(row["pose_cache"]).exists())
    if missing_frames:
        raise FileNotFoundError(
            f"{missing_frames} test frame caches are missing. Re-run preprocessing."
        )
    if mode in {"pose", "fusion"} and missing_poses:
        if mode == "pose" and missing_poses >= len(test_rows):
            raise FileNotFoundError(
                "All test pose caches are missing; pose-only evaluation would be meaningless. "
                "Run the pose preprocessing stage first."
            )
        logger.warning("%d test pose caches are missing; zero-pose fallback will be used.", missing_poses)

    dataset, loader = build_dataloader(
        config,
        manifest_path,
        classes,
        train=False,
        batch_size=batch_size,
        num_workers=num_workers,
        mode=mode,
        expected_split="test",
    )
    use_amp = bool(config["training"].get("amp", True)) and device.type == "cuda"
    logger.info(
        "Evaluating %s | split %d | %d samples | device %s | AMP %s",
        checkpoint_path,
        split,
        len(dataset),
        device,
        use_amp,
    )

    reset_cuda_peak_memory()
    start = time.perf_counter()
    labels_all: list[np.ndarray] = []
    preds_all: list[np.ndarray] = []
    probs_all: list[np.ndarray] = []
    video_ids: list[str] = []
    confidence_all: list[np.ndarray] = []
    for batch in loader:
        labels = batch["label"].to(device, non_blocking=True)
        kwargs: dict[str, Any] = {}
        if mode in {"rgb", "fusion"}:
            kwargs["rgb"] = batch["rgb"].to(device, non_blocking=True)
        if mode in {"pose", "fusion"}:
            kwargs["pose"] = batch["pose"].to(device, non_blocking=True)
            kwargs["pose_mask"] = batch["pose_mask"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(**kwargs)["logits"]
        probabilities = torch.softmax(logits.float(), dim=1)
        preds = probabilities.argmax(dim=1)
        labels_all.append(labels.cpu().numpy())
        preds_all.append(preds.cpu().numpy())
        probs_all.append(probabilities.cpu().numpy())
        confidence_all.append(probabilities.max(dim=1).values.cpu().numpy())
        video_ids.extend(list(batch["video_id"]))
        logger.info("Evaluated %d/%d samples", len(video_ids), len(dataset))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    peak_mb = cuda_peak_memory_mb()
    y_true = np.concatenate(labels_all)
    y_pred = np.concatenate(preds_all)
    probabilities = np.concatenate(probs_all)
    confidences = np.concatenate(confidence_all)

    metrics = compute_classification_metrics(y_true, y_pred, len(classes), classes)
    metrics.update(
        {
            "experiment": payload.get("extra", {}).get("experiment", checkpoint_path.parent.parent.name),
            "checkpoint": str(checkpoint_path),
            "checkpoint_created_at": payload.get("created_at"),
            "checkpoint_epoch": int(payload.get("epoch", 0)),
            "split": split,
            "official_test": True,
            "dataset": "UCF101",
            "mode": mode,
            "num_frames": int(config["data"]["num_frames"]),
            "image_size": int(config["data"]["image_size"]),
            "device": str(device),
            "inference_time_s": float(elapsed),
            "inference_ms_per_sample": float(1000.0 * elapsed / max(len(y_true), 1)),
            "samples_per_second": float(len(y_true) / max(elapsed, 1e-9)),
            "gpu_peak_mb": peak_mb,
            "top5_accuracy": top_k_accuracy(y_true, probabilities, k=min(5, len(classes))),
            "missing_pose_caches": int(missing_poses),
            "evaluated_at": utc_now_iso(),
            "test_manifest": str(manifest_path),
            "class_names": classes,
        }
    )

    experiment = str(metrics["experiment"] or "unknown")
    out = Path(output_dir) if output_dir else (
        path_for(config, "paths.evaluation_root") / experiment / f"split_{split}"
    )
    ensure_dir(out)
    artifacts = save_metrics_artifacts(metrics, out)
    predictions_path = out / "predictions.csv"
    with open(predictions_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["video_id", "true_index", "true_class", "predicted_index", "predicted_class",
             "confidence", "correct", "top5_indices", "top5_classes", "top5_probabilities"]
        )
        k = min(5, len(classes))
        top_indices = np.argsort(-probabilities, axis=1)[:, :k]
        for index, video_id in enumerate(video_ids):
            ids = top_indices[index].tolist()
            writer.writerow(
                [
                    video_id,
                    int(y_true[index]),
                    classes[int(y_true[index])],
                    int(y_pred[index]),
                    classes[int(y_pred[index])],
                    f"{float(confidences[index]):.6f}",
                    int(y_true[index] == y_pred[index]),
                    "|".join(str(i) for i in ids),
                    "|".join(classes[i] for i in ids),
                    "|".join(f"{float(probabilities[index, i]):.6f}" for i in ids),
                ]
            )
    metrics["predictions_csv"] = str(predictions_path)
    metrics["per_class_csv"] = str(artifacts["per_class_csv"])
    metrics["confusion_csv"] = str(artifacts["confusion_csv"])
    metrics["confusion_normalized_csv"] = str(artifacts["confusion_normalized_csv"])

    try:
        plots = plot_confusion_matrices(
            metrics["confusion_matrix"],
            classes,
            out,
            title=f"{experiment} - split {split}",
        )
        metrics["confusion_matrix_png"] = str(plots["normalized"])
        metrics["confusion_matrix_raw_png"] = str(plots["raw"])
        metrics["per_class_metrics_png"] = str(
            plot_per_class_metrics(
                metrics["per_class"],
                out / "per_class_metrics.png",
                title=f"{experiment} - split {split} - per-class metrics",
            )
        )
        metrics["metrics_bar_png"] = str(
            plot_metrics_bar(
                metrics,
                out / "metrics_bar.png",
                title=f"{experiment} - split {split} - test metrics",
            )
        )
        history = payload.get("history", [])
        if history:
            metrics["training_curves_png"] = str(
                plot_training_curves(
                    history,
                    out / "training_curves.png",
                    title=f"{experiment} - split {split}",
                )
            )
    except Exception as exc:  # noqa: BLE001 - plots should not invalidate metrics
        logger.warning("Could not generate evaluation plots: %s", exc)

    save_json(artifacts["metrics_json"], metrics)
    save_json(out / "evaluation.json", metrics)
    logger.info(
        "Split %d: accuracy %.4f | macro F1 %.4f | weighted F1 %.4f | %.2f ms/sample",
        split,
        metrics["accuracy"],
        metrics["macro_f1"],
        metrics["weighted_f1"],
        metrics["inference_ms_per_sample"],
    )
    return metrics


def write_comparison(evaluation_root: str | Path) -> Path:
    evaluation_root = Path(evaluation_root)
    rows = []
    for path in sorted(evaluation_root.rglob("metrics.json")):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                metrics = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(metrics, dict) or "accuracy" not in metrics:
            continue
        rows.append(
            metrics_summary_row(
                metrics,
                experiment=str(metrics.get("experiment", path.parent.parent.name)),
                split=int(metrics.get("split", 0)),
                checkpoint=metrics.get("checkpoint"),
            )
        )
    # Add actual mean rows for experiments evaluated on multiple splits.
    by_experiment: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_experiment.setdefault(str(row["experiment"]), []).append(row)
    mean_rows = []
    for experiment, items in by_experiment.items():
        if len(items) < 2:
            continue
        mean = {
            "experiment": experiment,
            "split": "mean",
            "mode": items[0].get("mode", ""),
            "num_classes": items[0].get("num_classes", ""),
            "checkpoint": "",
            "samples": int(sum(int(item["samples"]) for item in items)),
        }
        for key in (
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_precision",
            "weighted_recall",
            "weighted_f1",
            "top5_accuracy",
        ):
            if all(key in item for item in items):
                mean[key] = round(float(np.mean([float(item[key]) for item in items])), 6)
        mean_rows.append(mean)
    rows.extend(mean_rows)
    output = evaluation_root / "model_comparison.csv"
    ensure_dir(output.parent)
    fields = [
        "experiment", "split", "mode", "num_classes", "samples", "accuracy",
        "macro_precision", "macro_recall", "macro_f1",
        "weighted_precision", "weighted_recall", "weighted_f1",
        "top5_accuracy", "inference_ms_per_sample", "checkpoint",
    ]
    with open(output, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    save_json(evaluation_root / "model_comparison.json", rows)
    return output


def evaluate_splits(
    config: Mapping[str, Any],
    *,
    args: argparse.Namespace,
    logger: logging.Logger = LOGGER,
) -> dict[str, Any]:
    splits = [1, 2, 3] if str(args.split).lower() == "all" else [int(args.split)]
    class_lists = []
    for split in splits:
        metadata, _ = _test_manifest(config, split)
        class_lists.append(tuple(metadata.get("classes", [])))
    if len(set(class_lists)) > 1:
        raise ValueError(
            "Selected splits have different class lists; a mean across them would not be meaningful. "
            "Use consistent preprocessing class subsets for all splits."
        )
    results = []
    for split in splits:
        checkpoint = _checkpoint_for_split(args, split)
        if not checkpoint.exists():
            raise FileNotFoundError(
                f"Checkpoint for split {split} not found: {checkpoint}. "
                "Train this split first or pass --checkpoint-template."
            )
        split_output = (
            Path(args.output_dir) / f"split_{split}" if args.output_dir else None
        )
        result = evaluate_checkpoint(
            config,
            checkpoint,
            split,
            output_dir=split_output,
            device_spec=args.device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            logger=logger,
        )
        results.append(result)
    mean = average_metrics(results) if len(results) > 1 else None
    experiment = str(results[0].get("experiment", args.experiment or "unknown"))
    output_root = Path(args.output_dir) if args.output_dir else (
        path_for(config, "paths.evaluation_root") / experiment
    )
    ensure_dir(output_root)
    summary = {
        "experiment": experiment,
        "splits": splits,
        "individual": results,
        "mean": mean,
        "evaluated_at": utc_now_iso(),
        "protocol": "Official UCF101 test lists; no test data used during training or selection.",
    }
    save_json(output_root / "evaluation_summary.json", summary)
    if mean:
        save_json(output_root / "mean_metrics.json", mean)
    comparison = write_comparison(path_for(config, "paths.evaluation_root"))
    summary["comparison_csv"] = str(comparison)
    try:
        comparison_json = comparison.with_suffix(".json")
        if comparison_json.exists():
            with open(comparison_json, "r", encoding="utf-8") as handle:
                comparison_rows = json.load(handle)
            plot_model_comparison(
                comparison_rows,
                comparison.with_suffix(".png"),
                title="Model comparison on the official test split",
            )
    except Exception as exc:  # noqa: BLE001 - comparison plot is supplemental
        logger.warning("Could not generate model comparison chart: %s", exc)
    logger.info("Saved evaluation summary: %s", output_root / "evaluation_summary.json")
    logger.info("Model comparison: %s", comparison)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate UCF101 checkpoints on official test splits.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--experiment", default=None, help="Experiment name for checkpoint discovery.")
    parser.add_argument("--checkpoint", default=None, help="Explicit checkpoint for a single split.")
    parser.add_argument("--checkpoint-template", default=None,
                        help="Template with {experiment} and {split} placeholders.")
    parser.add_argument("--split", default="1", help="1, 2, 3 or all")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    validate_config(config)
    logger = setup_logger("evaluate", args.log_file)
    evaluate_splits(config, args=args, logger=logger)


if __name__ == "__main__":
    main()
