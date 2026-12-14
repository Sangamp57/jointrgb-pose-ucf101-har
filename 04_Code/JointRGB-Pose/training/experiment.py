"""Definitions for the four research experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from utils.config import path_for
from utils.helpers import ConfigError, deep_merge


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    title: str
    mode: str
    description: str
    overrides: Mapping[str, Any] = field(default_factory=dict)


EXPERIMENTS: dict[str, ExperimentSpec] = {
    "rgb_baseline": ExperimentSpec(
        name="rgb_baseline",
        title="Experiment 1 - RGB baseline",
        mode="rgb",
        description="Pretrained ResNet18 frame encoder + BiLSTM + mean temporal pooling.",
        overrides={
            "model": {
                "temporal_pooling": "mean",
                "fusion_strategy": "concat",
            }
        },
    ),
    "pose_baseline": ExperimentSpec(
        name="pose_baseline",
        title="Experiment 2 - Pose baseline",
        mode="pose",
        description="YOLOv8-pose 17-joint encoder + BiLSTM + temporal attention.",
        overrides={
            "model": {
                "temporal_pooling": "attention",
            }
        },
    ),
    "fusion_concat": ExperimentSpec(
        name="fusion_concat",
        title="Experiment 3 - RGB + pose concatenation fusion",
        mode="fusion",
        description="ResNet18 and pose BiLSTM features concatenated before classification.",
        overrides={
            "model": {
                "temporal_pooling": "mean",
                "fusion_strategy": "concat",
            }
        },
    ),
    "fusion_attention": ExperimentSpec(
        name="fusion_attention",
        title="Experiment 4 - RGB + pose attention fusion",
        mode="fusion",
        description="Temporal attention in both branches plus self-attention fusion.",
        overrides={
            "model": {
                "temporal_pooling": "attention",
                "fusion_strategy": "attention",
            }
        },
    ),
}


def get_experiment(name: str) -> ExperimentSpec:
    try:
        return EXPERIMENTS[name]
    except KeyError as exc:
        raise ConfigError(
            f"Unknown experiment {name!r}. Choose from: {', '.join(sorted(EXPERIMENTS))}"
        ) from exc


def configure_experiment(config: Mapping[str, Any], name: str) -> dict[str, Any]:
    """Return a copy of *config* with experiment-specific overrides applied."""
    spec = get_experiment(name)
    result = deep_merge({}, config)
    result = deep_merge(result, spec.overrides)
    result["experiment"] = {
        "name": spec.name,
        "title": spec.title,
        "mode": spec.mode,
        "description": spec.description,
    }
    return result


def experiment_paths(
    config: Mapping[str, Any], name: str, split: int
) -> dict[str, Path]:
    run_dir = path_for(config, "paths.runs_root") / name / f"split_{int(split)}"
    checkpoint_dir = path_for(config, "paths.checkpoints_root") / name / f"split_{int(split)}"
    return {"run_dir": run_dir, "checkpoint_dir": checkpoint_dir}
