"""Experiments 3/4: RGB + pose fusion.

Examples:
    python -m training.train_fusion --experiment fusion_concat --split 1
    python -m training.train_fusion --experiment fusion_attention --split 1
"""

from .trainer import build_arg_parser, run_training


def main() -> None:
    parser = build_arg_parser(
        "Train the multimodal RGB + pose UCF101 model.", "fusion_attention"
    )
    args = parser.parse_args()
    run_training("fusion", args)


if __name__ == "__main__":
    main()
