"""Run the complete UCF101 preprocessing, training and evaluation pipeline.

This is a convenience wrapper around the existing modules. It does not replace
them: each stage is executed as its own process so progress, logs and failures
remain easy to inspect.

Example:
    python -m training.run_full_pipeline \
        --config config/config.colab.yaml \
        --split all --epochs 30 \
        --rgb-batch-size 2 --pose-batch-size 8 --fusion-batch-size 2 \
        --eval-batch-size 4 --overwrite
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def _run(command: list[str], title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    print("$", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the complete UCF101 pipeline.")
    parser.add_argument("--config", default="config/config.colab.yaml")
    parser.add_argument("--split", default="all", help="1, 2, 3 or all")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--rgb-batch-size", type=int, default=2)
    parser.add_argument("--pose-batch-size", type=int, default=8)
    parser.add_argument("--fusion-batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2, help="Frame extraction workers.")
    parser.add_argument("--num-workers", type=int, default=None, help="Training data-loader workers.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-preprocess", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    if args.overwrite and args.resume:
        raise SystemExit("--overwrite and --resume are mutually exclusive.")
    if not Path(args.config).exists():
        raise SystemExit(f"Config not found: {args.config}. Run notebook Section 4 first.")

    python = sys.executable
    base = [python, "-m"]

    if not args.skip_preprocess:
        _run(
            [
                *base,
                "preprocessing.create_splits",
                "--config",
                args.config,
                "--split",
                args.split,
            ],
            "Stage 1/4 - build official splits",
        )
        _run(
            [
                *base,
                "preprocessing.prepare_dataset",
                "--config",
                args.config,
                "--split",
                args.split,
                "--stage",
                "frames",
                "--workers",
                str(args.workers),
            ],
            "Stage 2/4 - extract RGB frames",
        )
        _run(
            [
                *base,
                "preprocessing.prepare_dataset",
                "--config",
                args.config,
                "--split",
                args.split,
                "--stage",
                "pose",
            ],
            "Stage 3/4 - extract YOLO pose features",
        )
        _run(
            [
                *base,
                "preprocessing.prepare_dataset",
                "--config",
                args.config,
                "--split",
                args.split,
                "--stage",
                "manifest",
            ],
            "Stage 4/4 - build processed manifests",
        )

    if args.skip_train and args.skip_eval:
        print("\nPreprocessing finished. Training and evaluation were skipped.")
        return

    command = [
        *base,
        "training.run_all",
        "--config",
        args.config,
        "--split",
        args.split,
        "--rgb-batch-size",
        str(args.rgb_batch_size),
        "--pose-batch-size",
        str(args.pose_batch_size),
        "--fusion-batch-size",
        str(args.fusion_batch_size),
        "--eval-batch-size",
        str(args.eval_batch_size),
    ]
    if args.epochs is not None:
        command.extend(["--epochs", str(args.epochs)])
    if args.num_workers is not None:
        command.extend(["--num-workers", str(args.num_workers)])
    if args.device:
        command.extend(["--device", args.device])
    if args.overwrite:
        command.append("--overwrite")
    elif args.resume:
        command.append("--resume")
    if args.skip_train:
        command.append("--skip-train")
    if args.skip_eval:
        command.append("--skip-eval")

    _run(command, "Training and evaluation - all requested experiments")
    print("\nFull pipeline finished.")


if __name__ == "__main__":
    main()
