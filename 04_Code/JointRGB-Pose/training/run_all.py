"""Train and evaluate all four UCF101 experiments in one command.

Examples:
    # Current development config: 5 classes, 2 epochs, split 1
    python -m training.run_all --config config/config.colab.yaml --split 1 --epochs 2

    # Final benchmark: all three official splits
    python -m training.run_all --config config/config.colab.yaml --split all --epochs 20
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from utils.config import load_config, validate_config

EXPERIMENTS: list[tuple[str, list[str]]] = [
    ("rgb_baseline", ["-m", "training.train_rgb"]),
    ("pose_baseline", ["-m", "training.train_pose"]),
    ("fusion_concat", ["-m", "training.train_fusion", "--experiment", "fusion_concat"]),
    ("fusion_attention", ["-m", "training.train_fusion", "--experiment", "fusion_attention"]),
]


def _run(command: list[str]) -> None:
    print("\n$", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate every experiment.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--split", default="1", help="1, 2, 3 or all")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Fallback batch size for every model.")
    parser.add_argument("--rgb-batch-size", type=int, default=None)
    parser.add_argument("--pose-batch-size", type=int, default=None)
    parser.add_argument("--fusion-batch-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--experiments", nargs="+", default=[name for name, _ in EXPERIMENTS])
    parser.add_argument("--overwrite", action="store_true", help="Replace existing run directories.")
    parser.add_argument("--resume", action="store_true", help="Continue existing runs from latest.pt.")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    if args.overwrite and args.resume:
        raise SystemExit("--overwrite and --resume are mutually exclusive.")
    config = load_config(args.config)
    validate_config(config)
    splits = [1, 2, 3] if str(args.split).lower() == "all" else [int(args.split)]
    known = {name for name, _ in EXPERIMENTS}
    unknown = sorted(set(args.experiments) - known)
    if unknown:
        raise SystemExit(f"Unknown experiments: {unknown}. Choose from {sorted(known)}.")

    common: list[str] = ["--config", args.config]
    if args.epochs is not None:
        common.extend(["--epochs", str(args.epochs)])
    if args.batch_size is not None:
        common.extend(["--batch-size", str(args.batch_size)])
    if args.device:
        common.extend(["--device", args.device])
    if args.num_workers is not None:
        common.extend(["--num-workers", str(args.num_workers)])
    if args.overwrite:
        common.append("--overwrite")
    elif args.resume:
        common.extend(["--resume", "latest"])

    model_batch_sizes = {
        "rgb_baseline": args.rgb_batch_size,
        "pose_baseline": args.pose_batch_size,
        "fusion_concat": args.fusion_batch_size,
        "fusion_attention": args.fusion_batch_size,
    }

    for split in splits:
        for name, module in EXPERIMENTS:
            if name not in args.experiments:
                continue
            if not args.skip_train:
                command = [
                    sys.executable,
                    *module,
                    *common,
                    "--split",
                    str(split),
                ]
                batch_size = model_batch_sizes.get(name)
                if batch_size is not None:
                    command.extend(["--batch-size", str(batch_size)])
                _run(command)
        for name, _module in EXPERIMENTS:
            if name not in args.experiments:
                continue
            if args.skip_eval:
                continue
            command = [
                sys.executable,
                "-m",
                "training.evaluate",
                "--config",
                args.config,
                "--experiment",
                name,
                "--split",
                str(split),
                "--batch-size",
                str(args.eval_batch_size),
            ]
            if args.device:
                command.extend(["--device", args.device])
            _run(command)

    print("\nAll requested training and evaluation runs completed.")


if __name__ == "__main__":
    main()
