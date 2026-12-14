"""Explainability and qualitative visualizations for trained HAR checkpoints.

Outputs:
  - Grad-CAM heatmaps over sampled RGB frames (RGB and fusion models).
  - t-SNE projection of learned video-level features, colored by activity.
  - YOLO selected-person bounding boxes plus 17-keypoint skeletons.

These are diagnostic visualizations, not benchmark metrics. The official test
manifest is read only; no model selection uses these outputs.
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import cv2  # noqa: E402

from data.ucf101 import build_dataloader, load_split_metadata, read_manifest, resolve_cache_path  # noqa: E402
from inference.visualization import draw_pose  # noqa: E402
from preprocessing.feature_cache import load_frames_cache, load_pose_cache  # noqa: E402
from training.checkpoint import CheckpointError, build_model_from_checkpoint, load_checkpoint  # noqa: E402
from utils.config import load_config, path_for, validate_config  # noqa: E402
from utils.device import resolve_device  # noqa: E402
from utils.helpers import ensure_dir, save_json  # noqa: E402
from utils.logger import setup_logger  # noqa: E402

LOGGER = logging.getLogger("explain")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def _test_manifest(config: Mapping[str, Any], split: int) -> tuple[dict[str, Any], Path]:
    metadata = load_split_metadata(config, split)
    processed = metadata.get("processed_manifests", {})
    root = path_for(config, "paths.processed_root") / f"split_{int(split)}"
    value = processed.get("test")
    path = Path(value) if value else root / "test.csv"
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        path = root / "test.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Test manifest not found for split {split}. Run preprocessing.prepare_dataset first."
        )
    return metadata, path


def _checkpoint_path(config: Mapping[str, Any], args: argparse.Namespace) -> Path:
    if args.checkpoint:
        return Path(args.checkpoint)
    if not args.experiment:
        raise ValueError("Provide --experiment or --checkpoint for Grad-CAM/t-SNE.")
    return (
        path_for(config, "paths.checkpoints_root")
        / args.experiment
        / f"split_{int(args.split)}"
        / "best.pt"
    )


def _load_bundle(
    config: Mapping[str, Any],
    checkpoint: str | Path,
    split: int,
    device_spec: str | None,
) -> tuple[Any, dict[str, Any], list[str], dict[str, Any], torch.device]:
    metadata, _ = _test_manifest(config, split)
    classes = list(metadata.get("classes", []))
    if not classes:
        raise ValueError(f"Split {split} metadata has no class names.")
    payload = load_checkpoint(
        checkpoint,
        map_location="cpu",
        expected_classes=classes,
        expected_num_frames=int(config["data"]["num_frames"]),
        expected_image_size=int(config["data"]["image_size"]),
    )
    device = resolve_device(device_spec or str(config["inference"].get("device", "auto")))
    model = build_model_from_checkpoint(payload, device=device)
    return model, payload, classes, metadata, device


def _load_dataset(
    config: Mapping[str, Any],
    manifest_path: str | Path,
    classes: Sequence[str],
    mode: str,
) -> tuple[Any, Any]:
    return build_dataloader(
        config,
        manifest_path,
        classes,
        train=False,
        batch_size=1,
        num_workers=0,
        mode=mode,
        expected_split="test",
    )


def _denormalize_rgb(
    rgb: torch.Tensor,
    *,
    normalized: bool = True,
) -> np.ndarray:
    """Convert a ``[T, 3, H, W]`` tensor to ``[T, H, W, 3]`` uint8 RGB frames."""
    array = rgb.detach().float().cpu().numpy()
    array = np.transpose(array, (0, 2, 3, 1))
    if normalized:
        array = array * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(array * 255.0, 0, 255).astype(np.uint8)


def _model_inputs(
    model: Any,
    sample: Mapping[str, Any],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    kwargs: dict[str, torch.Tensor] = {}
    rgb = sample["rgb"].unsqueeze(0).to(device).clone().requires_grad_(True)
    if model.mode in {"rgb", "fusion"}:
        kwargs["rgb"] = rgb
    if model.mode in {"pose", "fusion"}:
        kwargs["pose"] = sample["pose"].unsqueeze(0).to(device)
        kwargs["pose_mask"] = sample["pose_mask"].unsqueeze(0).to(device)
    return kwargs


def _save_image_grid(
    images: Sequence[np.ndarray],
    titles: Sequence[str],
    path: str | Path,
    *,
    title: str,
    columns: int = 4,
) -> Path:
    if not images:
        raise ValueError("No images to save.")
    rows = int(np.ceil(len(images) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4.0 * columns, 3.3 * rows))
    axes = np.atleast_1d(axes).ravel()
    for axis, image, image_title in zip(axes, images, titles):
        axis.imshow(image)
        axis.set_title(image_title, fontsize=8)
        axis.axis("off")
    for axis in axes[len(images):]:
        axis.axis("off")
    fig.suptitle(title, fontsize=13)
    path = Path(path)
    ensure_dir(path.parent)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def gradcam_for_checkpoint(
    config: Mapping[str, Any],
    checkpoint: str | Path,
    split: int,
    output_dir: str | Path,
    *,
    video_id: str | None = None,
    device_spec: str | None = None,
    logger: logging.Logger = LOGGER,
) -> dict[str, Any]:
    """Compute Grad-CAM for one test video and save a frame grid."""
    model, _payload, classes, metadata, device = _load_bundle(
        config, checkpoint, split, device_spec
    )
    if model.rgb_encoder is None:
        raise ValueError("Grad-CAM requires an RGB or fusion checkpoint.")
    _, manifest = _test_manifest(config, split)
    dataset, _ = _load_dataset(config, manifest, classes, mode=model.mode)
    rows = list(dataset.rows)
    index = 0
    if video_id:
        for candidate_index, row in enumerate(rows):
            if row["video_id"] == video_id:
                index = candidate_index
                break
        else:
            raise ValueError(f"Video {video_id!r} is not in the test manifest.")
    sample = dataset[index]
    inputs = _model_inputs(model, sample, device)
    if "rgb" not in inputs:
        raise ValueError("Grad-CAM requires an RGB input.")

    target_layer = model.rgb_encoder.backbone.layer4[-1]
    captured: dict[str, torch.Tensor] = {}

    def _capture(_module: Any, _inputs: Any, output: torch.Tensor) -> None:
        captured["activations"] = output

    handle = target_layer.register_forward_hook(_capture)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            output = model(**inputs)
            logits = output["logits"]
            probabilities = torch.softmax(logits.float(), dim=1)
            predicted = int(probabilities.argmax(dim=1).item())
            target = predicted
            score = logits[0, target]
            activations = captured.get("activations")
            if activations is None:
                raise RuntimeError("Grad-CAM hook did not capture activations.")
            gradients = torch.autograd.grad(score, activations, retain_graph=False)[0]
    finally:
        handle.remove()

    acts = activations.detach().float().cpu().numpy()
    grads = gradients.detach().float().cpu().numpy()
    weights = grads.mean(axis=(2, 3), keepdims=True)
    cams = np.maximum((weights * acts).sum(axis=1), 0.0)
    frames = _denormalize_rgb(
        sample["rgb"],
        normalized=bool(config["data"].get("normalize_rgb", True)),
    )
    overlays: list[np.ndarray] = []
    colormap = plt.get_cmap("jet")
    for frame, cam in zip(frames, cams):
        cam = cam - float(cam.min())
        peak = float(cam.max())
        cam = cam / peak if peak > 0 else cam
        cam = cv2.resize(cam, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)
        heat = (colormap(cam)[..., :3] * 255.0).astype(np.uint8)
        overlays.append(cv2.addWeighted(frame, 0.55, heat, 0.45, 0.0))

    count = min(8, len(overlays))
    selected = np.linspace(0, len(overlays) - 1, num=count).round().astype(int).tolist()
    true_label = int(sample["label"])
    confidence = float(probabilities[0, predicted].detach().cpu())
    titles = [
        f"frame {i} | true: {classes[true_label]} | pred: {classes[predicted]} "
        f"({confidence:.2%})"
        for i in selected
    ]
    out = ensure_dir(output_dir)
    image_path = out / f"gradcam_{rows[index]['video_id']}.png"
    _save_image_grid(
        [overlays[i] for i in selected],
        titles,
        image_path,
        title=f"Grad-CAM | {rows[index]['video_id']} | split {split}",
    )
    metadata_out = {
        "video_id": rows[index]["video_id"],
        "true_class": classes[true_label],
        "predicted_class": classes[predicted],
        "confidence": confidence,
        "target_class": classes[target],
        "split": int(split),
        "checkpoint": str(checkpoint),
        "image": str(image_path),
        "method": "Grad-CAM on rgb_encoder.backbone.layer4[-1]",
    }
    save_json(out / "gradcam.json", metadata_out)
    logger.info("Saved Grad-CAM: %s", image_path)
    return metadata_out


@torch.no_grad()
def tsne_for_checkpoint(
    config: Mapping[str, Any],
    checkpoint: str | Path,
    split: int,
    output_dir: str | Path,
    *,
    limit: int | None = None,
    device_spec: str | None = None,
    logger: logging.Logger = LOGGER,
) -> dict[str, Any]:
    """Extract video-level features, run t-SNE and save a scatter plot + CSV."""
    from utils.plots import plot_tsne

    model, _payload, classes, _metadata, device = _load_bundle(
        config, checkpoint, split, device_spec
    )
    _, manifest = _test_manifest(config, split)
    dataset, loader = build_dataloader(
        config,
        manifest,
        classes,
        train=False,
        batch_size=8,
        num_workers=0,
        mode=model.mode,
        expected_split="test",
    )
    features: list[np.ndarray] = []
    labels: list[int] = []
    video_ids: list[str] = []
    for batch in loader:
        kwargs: dict[str, torch.Tensor] = {}
        if model.mode in {"rgb", "fusion"}:
            kwargs["rgb"] = batch["rgb"].to(device)
        if model.mode in {"pose", "fusion"}:
            kwargs["pose"] = batch["pose"].to(device)
            kwargs["pose_mask"] = batch["pose_mask"].to(device)
        output = model(**kwargs)
        features.append(output["fused_features"].detach().float().cpu().numpy())
        labels.extend(int(value) for value in batch["label"].tolist())
        video_ids.extend(str(value) for value in batch["video_id"])
        if limit is not None and len(labels) >= int(limit):
            break
    if len(labels) < 5:
        raise ValueError("At least 5 test samples are required for t-SNE.")
    matrix = np.concatenate(features, axis=0)[: len(labels)]
    projection, image_path = plot_tsne(
        matrix,
        np.asarray(labels),
        classes,
        Path(output_dir) / "tsne.png",
        title=f"t-SNE of {model.mode} features | split {split}",
    )
    out = ensure_dir(output_dir)
    csv_path = out / "tsne.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["video_id", "true_index", "true_class", "tsne_x", "tsne_y"])
        for video, label, point in zip(video_ids, labels, projection):
            writer.writerow([video, int(label), classes[int(label)], f"{point[0]:.6f}", f"{point[1]:.6f}"])
    save_json(
        out / "tsne.json",
        {
            "split": int(split),
            "checkpoint": str(checkpoint),
            "mode": model.mode,
            "samples": len(labels),
            "image": str(image_path),
            "csv": str(csv_path),
        },
    )
    logger.info("Saved t-SNE: %s", image_path)
    return {"image": str(image_path), "csv": str(csv_path), "samples": len(labels)}


def boxes_for_video(
    config: Mapping[str, Any],
    split: int,
    output_dir: str | Path,
    *,
    video_id: str | None = None,
    logger: logging.Logger = LOGGER,
) -> dict[str, Any]:
    """Draw the cached YOLO selected-person box and skeleton on sample frames."""
    metadata, manifest = _test_manifest(config, split)
    rows = read_manifest(manifest)
    row = None
    if video_id:
        row = next((item for item in rows if item["video_id"] == video_id), None)
        if row is None:
            raise ValueError(f"Video {video_id!r} is not in the test manifest.")
    else:
        row = rows[0]
    frames, frame_meta = load_frames_cache(resolve_cache_path(row["frame_cache"]))
    pose, bbox, detected, _pose_meta = load_pose_cache(
        resolve_cache_path(row["pose_cache"]),
        expected_frames=len(frames),
    )
    count = min(8, len(frames))
    selected = np.linspace(0, len(frames) - 1, num=count).round().astype(int).tolist()
    annotated = []
    titles = []
    threshold = float(config["pose"].get("conf", 0.25))
    for index in selected:
        image = draw_pose(
            frames[index],
            pose[index],
            bbox[index],
            normalized=True,
            confidence_threshold=threshold,
        )
        annotated.append(image)
        titles.append(
            f"{row['class_name']} | frame {index} | "
            f"pose={'yes' if bool(detected[index]) else 'no'}"
        )
    out = ensure_dir(output_dir)
    image_path = out / f"boxes_{row['video_id']}.png"
    _save_image_grid(
        annotated,
        titles,
        image_path,
        title=(
            f"YOLO selected-person bounding box + 17 keypoints | "
            f"{row['video_id']} | split {split}"
        ),
    )
    info = {
        "video_id": row["video_id"],
        "class_name": row["class_name"],
        "split": int(split),
        "image": str(image_path),
        "sampled_indices": selected,
        "detected_frames": int(np.asarray(detected).sum()),
        "total_frames": int(len(frames)),
        "source_path": row.get("source_path", ""),
        "sampled_indices_original": frame_meta.get("sampled_indices", []),
        "note": "Box and keypoints are the cached YOLOv8-pose selected-person detections.",
    }
    save_json(out / "boxes.json", info)
    logger.info("Saved bounding-box grid: %s", image_path)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM, t-SNE and YOLO box visualizations.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--split", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--video-id", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--gradcam", action="store_true")
    parser.add_argument("--tsne", action="store_true")
    parser.add_argument("--boxes", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Limit t-SNE samples (debug only).")
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args()
    if not (args.gradcam or args.tsne or args.boxes or args.all):
        args.all = True

    config = load_config(args.config)
    validate_config(config)
    logger = setup_logger("explain", args.log_file)
    output_root = Path(args.output_dir) if args.output_dir else (
        path_for(config, "paths.outputs_root")
        / "explain"
        / (args.experiment or "checkpoint")
        / f"split_{int(args.split)}"
    )
    ensure_dir(output_root)
    results: dict[str, Any] = {}

    if args.all or args.boxes:
        results["boxes"] = boxes_for_video(
            config,
            args.split,
            output_root / "boxes",
            video_id=args.video_id,
            logger=logger,
        )

    if args.all or args.gradcam:
        try:
            checkpoint = _checkpoint_path(config, args)
            results["gradcam"] = gradcam_for_checkpoint(
                config,
                checkpoint,
                args.split,
                output_root / "gradcam",
                video_id=args.video_id,
                device_spec=args.device,
                logger=logger,
            )
        except (CheckpointError, FileNotFoundError, ValueError) as exc:
            logger.warning("Skipping Grad-CAM: %s", exc)
            results["gradcam_error"] = str(exc)

    if args.all or args.tsne:
        try:
            checkpoint = _checkpoint_path(config, args)
            results["tsne"] = tsne_for_checkpoint(
                config,
                checkpoint,
                args.split,
                output_root / "tsne",
                limit=args.limit,
                device_spec=args.device,
                logger=logger,
            )
        except (CheckpointError, FileNotFoundError, ValueError) as exc:
            logger.warning("Skipping t-SNE: %s", exc)
            results["tsne_error"] = str(exc)

    save_json(output_root / "explain.json", results)
    logger.info("Explainability outputs: %s", output_root)


if __name__ == "__main__":
    main()
