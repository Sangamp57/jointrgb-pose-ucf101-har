"""RGB video branch: pretrained ResNet feature extractor."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def _build_backbone(backbone: str, pretrained: bool) -> tuple[nn.Module, int]:
    try:
        from torchvision import models as tv_models
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("torchvision is required for the RGB branch.") from exc

    name = backbone.lower()
    if name == "resnet18":
        weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        try:
            net = tv_models.resnet18(weights=weights)
        except Exception as exc:  # pragma: no cover - network-dependent
            raise RuntimeError(
                "Could not load pretrained ResNet18 weights. Check internet access, "
                "or set model.rgb_pretrained=false to train from scratch."
            ) from exc
    elif name == "resnet50":
        weights = tv_models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        try:
            net = tv_models.resnet50(weights=weights)
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "Could not load pretrained ResNet50 weights. Check internet access, "
                "or set model.rgb_pretrained=false to train from scratch."
            ) from exc
    else:
        raise ValueError(f"Unsupported RGB backbone: {backbone!r}")
    feature_dim = int(net.fc.in_features)
    net.fc = nn.Identity()
    return net, feature_dim


class RGBEncoder(nn.Module):
    """Encode a clip ``[B, T, 3, H, W]`` into ``[B, T, feature_dim]``."""

    def __init__(
        self,
        backbone: str = "resnet18",
        pretrained: bool = True,
        freeze_backbone: bool = False,
        feature_dim: int = 512,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone.lower()
        self.pretrained = bool(pretrained)
        self.freeze_backbone = bool(freeze_backbone)
        self.feature_dim = int(feature_dim)
        self.backbone, backbone_dim = _build_backbone(self.backbone_name, self.pretrained)
        self.projection = nn.Sequential(
            nn.Linear(backbone_dim, self.feature_dim),
            nn.LayerNorm(self.feature_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        if self.freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False
            self.backbone.eval()

    def train(self, mode: bool = True) -> "RGBEncoder":
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        if clips.ndim != 5:
            raise ValueError(f"clips must be [B, T, C, H, W], got {tuple(clips.shape)}")
        batch, time, channels, height, width = clips.shape
        if channels != 3:
            raise ValueError("RGB clips must have 3 channels.")
        frames = clips.reshape(batch * time, channels, height, width)
        features = self.backbone(frames)
        features = self.projection(features)
        return features.reshape(batch, time, self.feature_dim)

    def config(self) -> dict[str, Any]:
        return {
            "backbone": self.backbone_name,
            "pretrained": self.pretrained,
            "freeze_backbone": self.freeze_backbone,
            "feature_dim": self.feature_dim,
        }
