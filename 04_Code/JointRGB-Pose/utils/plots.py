"""Matplotlib plotting helpers (headless-safe)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .helpers import ensure_dir  # noqa: E402


def _finalize(fig: plt.Figure, path: str | Path, rect: Sequence[float] | None = None) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    fig.tight_layout(rect=rect)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def _history_values(history: Sequence[Mapping[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for row in history:
        value = row.get(key)
        try:
            values.append(float(value) if value is not None else float("nan"))
        except (TypeError, ValueError):
            values.append(float("nan"))
    return values


def plot_training_curves(
    history: Sequence[Mapping[str, Any]],
    path: str | Path,
    title: str = "Training history",
) -> Path:
    """Plot loss, accuracy, macro precision/recall/F1 and learning rate."""
    if not history:
        raise ValueError("History is empty.")
    epochs = [int(row.get("epoch", i + 1)) for i, row in enumerate(history)]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    fig.suptitle(title, fontsize=14)
    axes = axes.ravel()

    panels = [
        ("Loss", "train_loss", "val_loss", "Cross entropy"),
        ("Accuracy", "train_accuracy", "val_accuracy", "Accuracy"),
        ("Macro F1", "train_macro_f1", "val_macro_f1", "Macro F1"),
        ("Macro precision", "train_macro_precision", "val_macro_precision", "Precision"),
        ("Macro recall", "train_macro_recall", "val_macro_recall", "Recall"),
    ]
    for axis, (title_text, train_key, val_key, ylabel) in zip(axes, panels):
        train_values = _history_values(history, train_key)
        val_values = _history_values(history, val_key)
        if not all(np.isnan(train_values)):
            axis.plot(epochs, train_values, marker="o", label="train")
        if not all(np.isnan(val_values)):
            axis.plot(epochs, val_values, marker="s", linestyle="--", label="validation")
        axis.set_title(title_text)
        axis.set_xlabel("Epoch")
        axis.set_ylabel(ylabel)
        if title_text != "Loss":
            axis.set_ylim(0, 1.02)
        axis.grid(alpha=0.25)
        if axis.get_legend_handles_labels()[0]:
            axis.legend()

    lr_values = _history_values(history, "lr")
    if not all(np.isnan(lr_values)):
        axes[5].plot(epochs, lr_values, marker="o", color="tab:orange", label="learning rate")
        axes[5].set_yscale("log")
        axes[5].legend()
    else:
        weighted_f1 = _history_values(history, "val_weighted_f1")
        if not all(np.isnan(weighted_f1)):
            axes[5].plot(epochs, weighted_f1, marker="o", color="tab:green", label="val weighted F1")
            axes[5].legend()
    axes[5].set_title("Learning rate")
    axes[5].set_xlabel("Epoch")
    axes[5].set_ylabel("LR / weighted F1")
    axes[5].grid(alpha=0.25)
    return _finalize(fig, path, rect=(0, 0, 1, 0.95))


def plot_confusion_matrix(
    confusion: Sequence[Sequence[int]] | np.ndarray,
    class_names: Sequence[str],
    path: str | Path,
    title: str = "Confusion matrix",
    normalize: bool = True,
) -> Path:
    cm = np.asarray(confusion, dtype=np.float64)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError("confusion matrix must be square.")
    if cm.shape[0] != len(class_names):
        raise ValueError("Number of class names must match the confusion matrix.")
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)
    n = cm.shape[0]
    size = max(8.0, min(28.0, n * 0.24))
    fig, ax = plt.subplots(figsize=(size, size))
    image = ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1 if normalize else None)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ticks = np.arange(n)
    font = max(4, min(9, 180 // max(n, 1)))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=90, fontsize=font)
    ax.set_yticklabels(class_names, fontsize=font)
    if n <= 30:
        threshold = cm.max() / 2 if cm.size else 0
        for i in range(n):
            for j in range(n):
                value = cm[i, j]
                ax.text(
                    j,
                    i,
                    f"{value:.2f}" if normalize else f"{int(value)}",
                    ha="center",
                    va="center",
                    fontsize=max(5, font - 2),
                    color="white" if value > threshold else "black",
                )
    return _finalize(fig, path)


def plot_confusion_matrices(
    confusion: Sequence[Sequence[int]] | np.ndarray,
    class_names: Sequence[str],
    output_dir: str | Path,
    title: str = "Confusion matrix",
) -> dict[str, Path]:
    """Save both count and row-normalized confusion-matrix heatmaps."""
    out = ensure_dir(output_dir)
    raw = plot_confusion_matrix(
        confusion,
        class_names,
        out / "confusion_matrix_raw.png",
        title=f"{title} - counts",
        normalize=False,
    )
    normalized = plot_confusion_matrix(
        confusion,
        class_names,
        out / "confusion_matrix.png",
        title=f"{title} - row normalized",
        normalize=True,
    )
    return {"raw": raw, "normalized": normalized}


def plot_per_class_metrics(
    per_class: Sequence[Mapping[str, Any]],
    path: str | Path,
    title: str = "Per-class precision, recall and F1",
) -> Path:
    """Heatmap with one row per class and precision/recall/F1 columns."""
    rows = [row for row in per_class if int(row.get("support", 0)) > 0] or list(per_class)
    if not rows:
        raise ValueError("per_class is empty.")
    names = [str(row.get("class_name", row.get("class_index", ""))) for row in rows]
    values = np.asarray(
        [
            [
                float(row.get("precision", 0.0)),
                float(row.get("recall", 0.0)),
                float(row.get("f1", 0.0)),
            ]
            for row in rows
        ],
        dtype=np.float64,
    )
    n = len(rows)
    height = max(4.0, min(40.0, n * 0.25))
    fig, ax = plt.subplots(figsize=(7.5, height))
    image = ax.imshow(values, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Precision", "Recall", "F1"])
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels(names, fontsize=max(4, min(9, 180 // max(n, 1))))
    if n <= 40:
        for i in range(n):
            for j in range(3):
                value = values[i, j]
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=max(5, min(8, 140 // max(n, 1))),
                    color="white" if value > 0.55 else "black",
                )
    return _finalize(fig, path)


def plot_metrics_bar(
    metrics: Mapping[str, Any],
    path: str | Path,
    title: str = "Evaluation metrics",
) -> Path:
    """Bar chart for the main scalar classification metrics."""
    candidates = [
        ("Accuracy", "accuracy"),
        ("Macro precision", "macro_precision"),
        ("Macro recall", "macro_recall"),
        ("Macro F1", "macro_f1"),
        ("Weighted F1", "weighted_f1"),
        ("Top-5 accuracy", "top5_accuracy"),
    ]
    names = [label for label, key in candidates if key in metrics]
    values = [float(metrics[key]) for _, key in candidates if key in metrics]
    if not values:
        raise ValueError("No recognized metrics to plot.")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.bar(names, values, color=["#2f6fed", "#4aa3df", "#36b37e", "#8f5bd7", "#ff9f43", "#e05d5d"][: len(values)])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", rotation=20)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.3f}", ha="center", fontsize=9)
    return _finalize(fig, path)


def plot_model_comparison(
    rows: Sequence[Mapping[str, Any]],
    path: str | Path,
    title: str = "Model comparison on the official test split",
) -> Path:
    """Grouped bar chart: one subplot per metric, bars grouped by split."""
    if not rows:
        raise ValueError("comparison rows are empty.")
    metrics = [
        ("Accuracy", "accuracy"),
        ("Macro precision", "macro_precision"),
        ("Macro recall", "macro_recall"),
        ("Macro F1", "macro_f1"),
        ("Weighted F1", "weighted_f1"),
        ("Top-5 accuracy", "top5_accuracy"),
    ]
    metrics = [(label, key) for label, key in metrics if any(key in row for row in rows)]
    if not metrics:
        raise ValueError("No recognized metric columns in comparison rows.")
    experiments = sorted({str(row.get("experiment", "unknown")) for row in rows})
    splits = sorted(
        {str(row.get("split", "")) for row in rows if str(row.get("split", "")).lower() != "mean"},
        key=lambda value: (0, int(value)) if value.isdigit() else (1, value),
    )
    if not splits:
        splits = [str(row.get("split", "")) for row in rows]
    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    fig.suptitle(title, fontsize=14)
    axes = axes.ravel()
    width = 0.8 / max(len(splits), 1)
    x = np.arange(len(experiments))
    for axis, (label, key) in zip(axes, metrics):
        for index, split in enumerate(splits):
            values = []
            for experiment in experiments:
                match = next(
                    (
                        row
                        for row in rows
                        if str(row.get("experiment")) == experiment and str(row.get("split")) == split
                    ),
                    None,
                )
                values.append(float(match.get(key, 0.0)) if match else 0.0)
            axis.bar(
                x + (index - (len(splits) - 1) / 2) * width,
                values,
                width=width,
                label=f"split {split}",
                color=colors[index % len(colors)],
            )
        axis.set_title(label)
        axis.set_xticks(x)
        axis.set_xticklabels(experiments, rotation=20, ha="right", fontsize=8)
        axis.set_ylim(0, 1.02)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(fontsize=7)
    for axis in axes[len(metrics):]:
        axis.axis("off")
    return _finalize(fig, path, rect=(0, 0, 1, 0.95))


def plot_tsne(
    features: Sequence[Sequence[float]] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    class_names: Sequence[str],
    path: str | Path,
    title: str = "t-SNE of learned video features",
    random_state: int = 42,
) -> tuple[np.ndarray, Path]:
    """Project features to 2D with t-SNE and save a class-colored scatter plot.

    Returns the ``[N, 2]`` projection so the caller can also save a CSV.
    """
    from sklearn.manifold import TSNE

    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if features.ndim != 2 or features.shape[0] != labels.size:
        raise ValueError("features must be [N, D] and labels must be [N].")
    if features.shape[0] < 5:
        raise ValueError("At least 5 samples are required for t-SNE.")
    perplexity = min(30.0, max(2.0, (features.shape[0] - 1) / 3.0))
    perplexity = min(perplexity, max(2.0, features.shape[0] - 1))
    projection = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=random_state,
    ).fit_transform(features)

    unique = sorted(set(int(label) for label in labels))
    cmap = plt.get_cmap("tab20" if len(unique) <= 20 else "gist_ncar")
    fig, ax = plt.subplots(figsize=(9, 7))
    for index, label in enumerate(unique):
        mask = labels == label
        name = class_names[label] if 0 <= label < len(class_names) else f"class {label}"
        ax.scatter(
            projection[mask, 0],
            projection[mask, 1],
            s=48,
            alpha=0.85,
            color=cmap(index % cmap.N),
            label=name,
            edgecolors="white",
            linewidths=0.5,
        )
    ax.set_title(title)
    ax.set_xlabel("t-SNE component 1")
    ax.set_ylabel("t-SNE component 2")
    ax.grid(alpha=0.2)
    if len(unique) <= 20:
        ax.legend(fontsize=7, loc="best", frameon=True)
    else:
        ax.text(0.01, 0.99, f"{len(unique)} classes", transform=ax.transAxes, va="top", fontsize=8)
    return projection, _finalize(fig, path)
