"""Shared application context passed to Streamlit pages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from inference.model_loader import CheckpointInfo, ModelRegistry
from inference.predictor import ActivityPredictor
from preprocessing.extract_pose import PoseExtractor


@dataclass
class AppContext:
    config: Mapping[str, Any]
    registry: ModelRegistry
    database_path: Path
    device_spec: str
    device_info: dict[str, Any]
    get_predictor: Callable[[str | Path], ActivityPredictor]
    get_pose_extractor: Callable[[], PoseExtractor]
    refresh_models: Callable[[], None]

    def selected_info(self, path: str | Path | None) -> CheckpointInfo | None:
        if not path:
            return None
        return self.registry.get(path)
