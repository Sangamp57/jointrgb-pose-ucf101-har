"""Classification metrics and persistence helpers."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .helpers import ensure_dir, save_json, to_jsonable


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    num_classes: int,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute overall, weighted and per-class metrics.

    All 101 labels are included even when a split subset is absent, so the
    per-class report remains comparable across experiments.
    """
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same length.")
    if y_true.size == 0:
        raise ValueError("Cannot compute metrics for an empty prediction set.")
    labels = np.arange(int(num_classes))
    names = list(class_names) if class_names is not None else [f"class_{i}" for i in range(num_classes)]
    if len(names) != num_classes:
        raise ValueError(f"Expected {num_classes} class names, got {len(names)}.")

    accuracy = float((y_true == y_pred).mean())
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class = [
        {
            "class_index": int(i),
            "class_name": names[i],
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i in range(num_classes)
    ]
    return {
        "num_samples": int(y_true.size),
        "num_classes": int(num_classes),
        "accuracy": accuracy,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "per_class": per_class,
        "class_names": names,
        "confusion_matrix": to_jsonable(cm),
    }


def compute_epoch_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    num_classes: int,
) -> dict[str, float]:
    """Compute epoch-level accuracy, macro precision/recall/F1 and weighted F1.

    The training loop calls this every epoch, so it uses tensor operations rather
    than sklearn to keep the overhead small.
    """
    import torch

    true = torch.as_tensor(np.asarray(y_true), dtype=torch.long)
    pred = torch.as_tensor(np.asarray(y_pred), dtype=torch.long)
    if true.numel() == 0:
        return {
            "accuracy": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "weighted_f1": 0.0,
        }
    accuracy = (true == pred).float().mean().item()
    precisions: list[float] = []
    recalls: list[float] = []
    f1_scores: list[float] = []
    supports: list[int] = []
    for index in range(num_classes):
        tp = int(((pred == index) & (true == index)).sum().item())
        fp = int(((pred == index) & (true != index)).sum().item())
        fn = int(((pred != index) & (true == index)).sum().item())
        support = int((true == index).sum().item())
        precisions.append(tp / (tp + fp) if tp + fp else 0.0)
        recalls.append(tp / (tp + fn) if tp + fn else 0.0)
        f1_scores.append((2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0)
        supports.append(support)
    total = sum(supports)
    weighted_f1 = (
        sum(f1 * support for f1, support in zip(f1_scores, supports)) / total
        if total
        else 0.0
    )
    return {
        "accuracy": float(accuracy),
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1_scores)),
        "weighted_f1": float(weighted_f1),
    }


def normalized_confusion_matrix(
    confusion: Sequence[Sequence[int]] | np.ndarray,
) -> np.ndarray:
    """Return a row-normalized confusion matrix.

    Rows are true labels, so each row shows the fraction of that class predicted
    as every class (recall-normalized). Empty rows stay all zeros.
    """
    cm = np.asarray(confusion, dtype=np.float64)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError("confusion matrix must be square.")
    row_sums = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)


def top_k_accuracy(
    y_true: Sequence[int] | np.ndarray,
    probabilities: np.ndarray,
    k: int = 5,
) -> float:
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    probabilities = np.asarray(probabilities)
    if probabilities.ndim != 2 or probabilities.shape[0] != y_true.size:
        raise ValueError("probabilities must be [N, num_classes].")
    k = min(int(k), probabilities.shape[1])
    top_k = np.argpartition(-probabilities, kth=k - 1, axis=1)[:, :k]
    return float(np.mean([label in row for label, row in zip(y_true, top_k)]))


def average_metrics(metrics_list: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Average split-level metrics and store standard deviations."""
    if not metrics_list:
        raise ValueError("metrics_list is empty.")
    keys = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
        "top5_accuracy",
    ]
    available = [key for key in keys if all(key in metrics for metrics in metrics_list)]
    mean = {key: float(np.mean([float(m[key]) for m in metrics_list])) for key in available}
    std = {key: float(np.std([float(m[key]) for m in metrics_list], ddof=0)) for key in available}
    return {
        "num_splits": len(metrics_list),
        "mean": mean,
        "std": std,
        "splits": [dict(m) for m in metrics_list],
    }


def save_metrics_artifacts(
    metrics: Mapping[str, Any],
    output_dir: str | Path,
    prefix: str = "",
) -> dict[str, Path]:
    """Write metrics.json, per_class.csv, and raw + normalized confusion CSVs."""
    out = ensure_dir(output_dir)
    stem = f"{prefix}_" if prefix else ""
    json_path = out / f"{stem}metrics.json"
    save_json(json_path, metrics)

    per_class_path = out / f"{stem}per_class.csv"
    rows = list(metrics.get("per_class", []))
    if rows:
        with open(per_class_path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    cm_path = out / f"{stem}confusion_matrix.csv"
    cm_norm_path = out / f"{stem}confusion_matrix_normalized.csv"
    cm = metrics.get("confusion_matrix")
    if cm is not None:
        with open(cm_path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["true\\pred"] + [str(i) for i in range(len(cm))])
            for index, row in enumerate(cm):
                writer.writerow([str(index)] + [str(int(v)) for v in row])
        normalized = normalized_confusion_matrix(cm)
        with open(cm_norm_path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["true\\pred"] + [str(i) for i in range(len(cm))])
            for index, row in enumerate(normalized):
                writer.writerow([str(index)] + [f"{float(v):.6f}" for v in row])

    paths = {"metrics_json": json_path}
    if rows:
        paths["per_class_csv"] = per_class_path
    if cm is not None:
        paths["confusion_csv"] = cm_path
        paths["confusion_normalized_csv"] = cm_norm_path
    return paths


def metrics_summary_row(
    metrics: Mapping[str, Any],
    experiment: str,
    split: int,
    checkpoint: str | None = None,
) -> dict[str, Any]:
    return {
        "experiment": experiment,
        "split": split,
        "mode": metrics.get("mode", ""),
        "num_classes": metrics.get("num_classes", ""),
        "checkpoint": checkpoint or "",
        "samples": metrics.get("num_samples", 0),
        "accuracy": round(float(metrics.get("accuracy", 0.0)), 6),
        "macro_precision": round(float(metrics.get("macro_precision", 0.0)), 6),
        "macro_recall": round(float(metrics.get("macro_recall", 0.0)), 6),
        "macro_f1": round(float(metrics.get("macro_f1", 0.0)), 6),
        "weighted_precision": round(float(metrics.get("weighted_precision", 0.0)), 6),
        "weighted_recall": round(float(metrics.get("weighted_recall", 0.0)), 6),
        "weighted_f1": round(float(metrics.get("weighted_f1", 0.0)), 6),
        "top5_accuracy": round(float(metrics.get("top5_accuracy", 0.0)), 6),
        "inference_ms_per_sample": round(float(metrics.get("inference_ms_per_sample", 0.0)), 4),
    }
