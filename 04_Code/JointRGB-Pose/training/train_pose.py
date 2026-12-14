"""Experiment 2: Pose-only baseline (YOLOv8 pose + BiLSTM + attention).

Example:
    python -m training.train_pose --config config/config.yaml --split 1 --epochs 20
"""

from .trainer import build_arg_parser, run_training


def main() -> None:
    parser = build_arg_parser("Train the pose-only UCF101 baseline.", "pose_baseline")
    args = parser.parse_args()
    run_training("pose", args)


if __name__ == "__main__":
    main()
