"""Package a trained checkpoint with a model card and metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any, Mapping

from training.checkpoint import load_checkpoint
from utils.config import load_config, path_for
from utils.helpers import ensure_dir, save_json, utc_now_iso
from utils.logger import setup_logger


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_checkpoint(
    config: Mapping[str, Any],
    checkpoint_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    include_evaluation: bool = True,
) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint_path)
    metadata = load_checkpoint(checkpoint_path, map_location="cpu")
    experiment = str(metadata.get("extra", {}).get("experiment", checkpoint_path.parent.parent.name))
    split = int(metadata.get("extra", {}).get("split", 0) or 0)
    root = Path(output_dir) if output_dir else (
        path_for(config, "paths.exports_root") / experiment / f"split_{split}"
    )
    ensure_dir(root)
    model_copy = root / "model.pt"
    shutil.copy2(checkpoint_path, model_copy)
    sidecar = checkpoint_path.with_suffix(checkpoint_path.suffix + ".json")
    if sidecar.exists():
        shutil.copy2(sidecar, model_copy.with_suffix(model_copy.suffix + ".json"))
    save_json(root / "classes.json", metadata["data"]["class_names"])
    save_json(root / "model_config.json", metadata["model"])

    eval_path = path_for(config, "paths.evaluation_root") / experiment / f"split_{split}" / "metrics.json"
    evaluation = None
    if include_evaluation and eval_path.exists():
        with open(eval_path, "r", encoding="utf-8") as handle:
            evaluation = json.load(handle)
        save_json(root / "evaluation.json", evaluation)

    history = metadata.get("history", [])
    save_json(root / "training_history.json", history)
    card = {
        "project": "JointRGB-Pose",
        "exported_at": utc_now_iso(),
        "experiment": experiment,
        "split": split,
        "checkpoint_format_version": metadata.get("format_version"),
        "checkpoint_created_at": metadata.get("created_at"),
        "epoch": metadata.get("epoch"),
        "mode": metadata["model"].get("mode"),
        "num_classes": int(metadata["data"]["num_classes"]),
        "num_frames": int(metadata["data"]["num_frames"]),
        "image_size": int(metadata["data"]["image_size"]),
        "class_names": metadata["data"]["class_names"],
        "model_config": metadata["model"],
        "training_metrics": metadata.get("metrics", {}),
        "evaluation_metrics": (
            {
                key: evaluation.get(key)
                for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "top5_accuracy")
            }
            if evaluation else None
        ),
        "checkpoint_sha256": _sha256(model_copy),
        "files": [
            "model.pt", "model.pt.json", "classes.json", "model_config.json",
            "training_history.json", "model_card.json",
        ],
        "notes": "Metrics are included only when produced by a real official-split evaluation run.",
    }
    save_json(root / "model_card.json", card)

    bundle = root / "JointRGB-Pose_model.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in card["files"]:
            path = root / name
            if path.exists():
                archive.write(path, arcname=name)
        if (root / "evaluation.json").exists():
            archive.write(root / "evaluation.json", arcname="evaluation.json")
    card["bundle"] = str(bundle)
    save_json(root / "model_card.json", card)
    return card


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a checkpoint bundle and model card.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--no-evaluation", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    logger = setup_logger("export")
    card = export_checkpoint(
        config,
        args.checkpoint,
        output_dir=args.output_dir,
        include_evaluation=not args.no_evaluation,
    )
    logger.info("Exported model card to %s", card["bundle"])


if __name__ == "__main__":
    main()
