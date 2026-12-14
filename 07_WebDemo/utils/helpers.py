"""General-purpose helpers: files, YAML/JSON, seeds, paths and serialization."""

from __future__ import annotations

import json
import os
import random
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, MutableMapping

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ConfigError(ValueError):
    """Raised when a configuration value is invalid."""


def ensure_dir(path: str | os.PathLike[str]) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_path(value: str | os.PathLike[str] | None, base: str | os.PathLike[str] | None = None) -> Path | None:
    """Resolve *value* against *base* (default: project root) if relative."""
    if value is None or value == "":
        return None
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (Path(base) if base is not None else PROJECT_ROOT) / path


def atomic_write_text(path: str | os.PathLike[str], text: str, encoding: str = "utf-8") -> None:
    path = Path(path)
    ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="\n") as handle:
            handle.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def load_yaml(path: str | os.PathLike[str]) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Expected a mapping in YAML file: {path}")
    return data


def save_yaml(path: str | os.PathLike[str], data: Mapping[str, Any]) -> None:
    atomic_write_text(path, yaml.safe_dump(dict(data), sort_keys=False, allow_unicode=True))


def load_json(path: str | os.PathLike[str]) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: str | os.PathLike[str], data: Any, indent: int = 2) -> None:
    atomic_write_text(path, json.dumps(to_jsonable(data), indent=indent, ensure_ascii=False))


def deep_merge(base: MutableMapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge *override* into a copy of *base*."""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], MutableMapping) and isinstance(value, Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _parse_scalar(text: str) -> Any:
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def set_by_dot_path(config: MutableMapping[str, Any], dotted: str, value: Any) -> None:
    parts = [part for part in dotted.split(".") if part]
    if not parts:
        raise ConfigError("Empty configuration key.")
    cursor: MutableMapping[str, Any] = config
    for part in parts[:-1]:
        if part not in cursor or not isinstance(cursor[part], MutableMapping):
            cursor[part] = {}
        cursor = cursor[part]
    cursor[parts[-1]] = value


def apply_dot_overrides(config: MutableMapping[str, Any], overrides: Iterable[str] | None) -> None:
    """Apply overrides such as ``training.batch_size=2`` in place."""
    for item in overrides or []:
        if "=" not in item:
            raise ConfigError(f"Override must be KEY=VALUE, got: {item!r}")
        key, raw = item.split("=", 1)
        set_by_dot_path(config, key.strip(), _parse_scalar(raw.strip()))


def apply_environment_overrides(config: MutableMapping[str, Any]) -> None:
    """Apply documented environment overrides.

    Short names map to common paths; ``JRPG__section__key`` is generic.
    Examples: JRPG_UCF101_ROOT, JRPG_PROCESSED_ROOT, JRPG_DEVICE,
    JRPG__training__batch_size=2.
    """
    short = {
        "JRPG_UCF101_ROOT": "paths.ucf101_root",
        "JRPG_DATA_ROOT": "paths.data_root",
        "JRPG_SPLITS_ROOT": "paths.splits_root",
        "JRPG_PROCESSED_ROOT": "paths.processed_root",
        "JRPG_CHECKPOINTS_ROOT": "paths.checkpoints_root",
        "JRPG_OUTPUTS_ROOT": "paths.outputs_root",
        "JRPG_DATABASE": "paths.database",
        "JRPG_DEVICE": "inference.device",
        "JRPG_NUM_WORKERS": "training.num_workers",
    }
    for env_key, dotted in short.items():
        if env_key in os.environ:
            set_by_dot_path(config, dotted, _parse_scalar(os.environ[env_key]))
    for env_key, raw in os.environ.items():
        if not env_key.startswith("JRPG__"):
            continue
        dotted = env_key[len("JRPG__"):].replace("__", ".")
        set_by_dot_path(config, dotted, _parse_scalar(raw))


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:  # utilities remain usable without torch
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def to_jsonable(value: Any) -> Any:
    """Convert numpy containers/scalars and Paths into JSON-safe objects."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    return value


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {sec:02d}s"
    return f"{minutes}m {sec:02d}s"


def human_bytes(num_bytes: float | None) -> str:
    if num_bytes is None:
        return "n/a"
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(num_bytes)
    for unit in units:
        if abs(value) < 1024 or unit == units[-1]:
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def safe_stem(value: str) -> str:
    stem = Path(value).stem
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", stem)


def unique_preserve_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def chunked(items: Iterable[Any], size: int) -> Iterable[list[Any]]:
    if size < 1:
        raise ValueError("chunk size must be >= 1")
    chunk: list[Any] = []
    for item in items:
        chunk.append(item)
        if len(chunk) >= size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


class Timer:
    """Simple context manager that records elapsed wall-clock seconds."""

    def __init__(self) -> None:
        self.start = 0.0
        self.elapsed = 0.0

    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        return self

    def __exit__(self, *_: Any) -> None:
        self.elapsed = time.perf_counter() - self.start


def new_temp_dir(prefix: str = "jrpg-") -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix))
