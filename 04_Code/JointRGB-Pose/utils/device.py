"""Device selection and GPU diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


@dataclass(frozen=True)
class DeviceInfo:
    device: str
    type: str
    name: str
    cuda_available: bool
    cuda_device_count: int
    total_memory_bytes: int | None = None
    torch_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised on minimal installs
        raise RuntimeError("PyTorch is required. Install it with `pip install -r requirements.txt`.") from exc
    return torch


def resolve_device(spec: str | None = "auto"):
    """Resolve auto/cpu/cuda/cuda:N/mps into a torch.device.

    ``auto`` prefers CUDA, then Apple MPS, then CPU. An explicitly requested
    CUDA device raises a clear error when unavailable instead of silently
    changing the experiment's compute device.
    """
    torch = _torch()
    spec = (spec or "auto").strip().lower()
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if spec.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is not available in this Python environment. "
                "Install a CUDA-enabled PyTorch build or use device='cpu'/'auto'."
            )
        if ":" in spec:
            index = int(spec.split(":", 1)[1])
            if index >= torch.cuda.device_count():
                raise RuntimeError(f"CUDA device {index} does not exist ({torch.cuda.device_count()} found).")
        return torch.device(spec)
    if spec == "mps":
        if getattr(torch.backends, "mps", None) is None or not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available.")
        return torch.device("mps")
    if spec == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unknown device specification: {spec!r}")


def device_info(spec: str | None = "auto") -> DeviceInfo:
    torch = _torch()
    device = resolve_device(spec)
    cuda_available = bool(torch.cuda.is_available())
    count = int(torch.cuda.device_count()) if cuda_available else 0
    name = "CPU"
    total_memory = None
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        name = props.name
        total_memory = int(props.total_memory)
        device = torch.device(f"cuda:{index}")
    elif device.type == "mps":
        name = "Apple MPS"
    return DeviceInfo(
        device=str(device),
        type=device.type,
        name=name,
        cuda_available=cuda_available,
        cuda_device_count=count,
        total_memory_bytes=total_memory,
        torch_version=torch.__version__,
    )


def ultralytics_device(spec: str | None = "auto") -> str:
    """Return a device string understood by Ultralytics."""
    spec = (spec or "auto").strip().lower()
    if spec.isdigit():
        try:
            import torch

            if torch.cuda.is_available() and int(spec) < torch.cuda.device_count():
                return f"cuda:{int(spec)}"
        except ImportError:
            pass
        return "cpu"
    try:
        device = resolve_device(spec)
    except (RuntimeError, ValueError):
        return "cpu"
    if device.type == "cuda":
        return str(device)
    return "cpu"


def supports_amp(device) -> bool:
    return getattr(device, "type", str(device)) == "cuda"


def cuda_peak_memory_mb() -> float | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return float(torch.cuda.max_memory_allocated() / (1024**2))


def reset_cuda_peak_memory() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
