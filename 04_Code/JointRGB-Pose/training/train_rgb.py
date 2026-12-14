"""Experiment 1: RGB-only baseline (ResNet18 + BiLSTM).

Example:
    python -m training.train_rgb --config config/config.yaml --split 1 --epochs 20
"""

from .trainer import build_arg_parser, run_training


def main() -> None:
    parser = build_arg_parser("Train the RGB-only UCF101 baseline.", "rgb_baseline")
    args = parser.parse_args()
    run_training("rgb", args)


if __name__ == "__main__":
    main()
