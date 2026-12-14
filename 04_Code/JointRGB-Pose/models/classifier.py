"""Unified multimodal classifier with RGB-only, pose-only and fusion modes."""

from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import nn

from .fusion import build_fusion
from .lstm import TemporalEncoder
from .pose_encoder import PoseEncoder
from .rgb_encoder import RGBEncoder

VALID_MODES = {"rgb", "pose", "fusion"}


class HARModel(nn.Module):
    """Two-stream HAR model.

    Modes:
        rgb:    ResNet -> BiLSTM -> temporal pooling -> classifier.
        pose:   joint encoder -> BiLSTM -> temporal pooling -> classifier.
        fusion: both branches -> concatenation or attention fusion -> classifier.

    ``forward`` accepts ``rgb`` ``[B,T,3,H,W]`` and/or ``pose``
    ``[B,T,17,3]`` depending on the mode and returns a dictionary with logits,
    branch features and attention diagnostics.
    """

    def __init__(
        self,
        mode: str = "fusion",
        num_classes: int = 101,
        rgb_backbone: str = "resnet18",
        rgb_pretrained: bool = True,
        freeze_rgb_backbone: bool = False,
        rgb_feature_dim: int = 512,
        rgb_dropout: float = 0.2,
        pose_joint_hidden: int = 64,
        pose_frame_dim: int = 256,
        pose_dropout: float = 0.3,
        pose_joint_encoder_type: str = "mlp",
        num_keypoints: int = 17,
        pose_input_dim: int = 3,
        temporal_hidden: int = 256,
        temporal_layers: int = 2,
        temporal_dropout: float = 0.3,
        temporal_bidirectional: bool = True,
        temporal_pooling: str = "attention",
        fusion_strategy: str = "attention",
        fusion_dim: int = 512,
        fusion_attention_heads: int = 4,
        fusion_dropout: float = 0.4,
        classifier_hidden: int = 256,
        classifier_dropout: float = 0.4,
    ) -> None:
        super().__init__()
        mode = mode.lower()
        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {sorted(VALID_MODES)}, got {mode!r}")
        if num_classes < 2:
            raise ValueError("num_classes must be >= 2.")
        self.mode = mode
        self.num_classes = int(num_classes)
        self.num_keypoints = int(num_keypoints)
        self.pose_input_dim = int(pose_input_dim)
        self.temporal_dim = int(temporal_hidden) * (2 if temporal_bidirectional else 1)
        self._rgb_dropout = float(rgb_dropout)
        self._pose_dropout = float(pose_dropout)
        self._pose_joint_hidden = int(pose_joint_hidden)
        self._pose_frame_dim = int(pose_frame_dim)
        self._temporal_dropout = float(temporal_dropout)
        self._fusion_dropout = float(fusion_dropout)
        self._fusion_attention_heads = int(fusion_attention_heads)
        self._classifier_hidden = int(classifier_hidden)
        self._classifier_dropout = float(classifier_dropout)

        self.rgb_encoder: RGBEncoder | None = None
        self.rgb_temporal: TemporalEncoder | None = None
        self.pose_encoder: PoseEncoder | None = None
        self.fusion: nn.Module | None = None

        if mode in {"rgb", "fusion"}:
            self.rgb_encoder = RGBEncoder(
                backbone=rgb_backbone,
                pretrained=rgb_pretrained,
                freeze_backbone=freeze_rgb_backbone,
                feature_dim=rgb_feature_dim,
                dropout=rgb_dropout,
            )
            self.rgb_temporal = TemporalEncoder(
                input_dim=rgb_feature_dim,
                hidden_dim=temporal_hidden,
                num_layers=temporal_layers,
                dropout=temporal_dropout,
                bidirectional=temporal_bidirectional,
                pooling=temporal_pooling,
            )
        if mode in {"pose", "fusion"}:
            self.pose_encoder = PoseEncoder(
                num_keypoints=self.num_keypoints,
                input_dim=self.pose_input_dim,
                joint_hidden=pose_joint_hidden,
                frame_dim=pose_frame_dim,
                dropout=pose_dropout,
                temporal_hidden=temporal_hidden,
                temporal_layers=temporal_layers,
                temporal_dropout=temporal_dropout,
                temporal_bidirectional=temporal_bidirectional,
                temporal_pooling=temporal_pooling,
                joint_encoder_type=pose_joint_encoder_type,
            )

        if mode == "fusion":
            assert self.rgb_temporal is not None and self.pose_encoder is not None
            self.fusion = build_fusion(
                strategy=fusion_strategy,
                rgb_dim=self.rgb_temporal.output_dim,
                pose_dim=self.pose_encoder.output_dim,
                out_dim=fusion_dim,
                num_heads=fusion_attention_heads,
                dropout=fusion_dropout,
            )
            classifier_input = int(fusion_dim)
        elif mode == "rgb":
            assert self.rgb_temporal is not None
            classifier_input = self.rgb_temporal.output_dim
        else:
            assert self.pose_encoder is not None
            classifier_input = self.pose_encoder.output_dim

        self.fusion_strategy = fusion_strategy
        self.classifier_input_dim = classifier_input
        layers: list[nn.Module] = [nn.LayerNorm(classifier_input)]
        if int(classifier_hidden) > 0:
            layers.extend(
                [
                    nn.Linear(classifier_input, int(classifier_hidden)),
                    nn.GELU(),
                    nn.Dropout(float(classifier_dropout)),
                ]
            )
            layers.append(nn.Linear(int(classifier_hidden), self.num_classes))
        else:
            layers.append(nn.Linear(classifier_input, self.num_classes))
        self.classifier = nn.Sequential(*layers)

    def forward(
        self,
        rgb: torch.Tensor | None = None,
        pose: torch.Tensor | None = None,
        pose_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        rgb_features: torch.Tensor | None = None
        pose_features: torch.Tensor | None = None
        rgb_attention: torch.Tensor | None = None
        pose_attention: torch.Tensor | None = None
        fusion_attention: torch.Tensor | None = None

        if self.mode in {"rgb", "fusion"}:
            if rgb is None:
                raise ValueError(f"RGB input is required for mode={self.mode!r}.")
            assert self.rgb_encoder is not None and self.rgb_temporal is not None
            sequence = self.rgb_encoder(rgb)
            rgb_features, rgb_attention, _ = self.rgb_temporal(sequence)
        if self.mode in {"pose", "fusion"}:
            if pose is None:
                raise ValueError(f"Pose input is required for mode={self.mode!r}.")
            assert self.pose_encoder is not None
            pose_features, pose_attention = self.pose_encoder(pose, frame_mask=pose_mask)

        if self.mode == "fusion":
            assert self.fusion is not None and rgb_features is not None and pose_features is not None
            fused, fusion_attention = self.fusion(rgb_features, pose_features)
        elif self.mode == "rgb":
            assert rgb_features is not None
            fused = rgb_features
        else:
            assert pose_features is not None
            fused = pose_features

        logits = self.classifier(fused)
        return {
            "logits": logits,
            "rgb_features": rgb_features,
            "pose_features": pose_features,
            "fused_features": fused,
            "attention_weights": {
                "rgb": rgb_attention,
                "pose": pose_attention,
                "fusion": fusion_attention,
            },
        }

    @torch.no_grad()
    def predict_proba(
        self,
        rgb: torch.Tensor | None = None,
        pose: torch.Tensor | None = None,
        pose_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return torch.softmax(self.forward(rgb=rgb, pose=pose, pose_mask=pose_mask)["logits"], dim=-1)

    def config(self) -> dict[str, Any]:
        """Serializable constructor arguments for checkpoint loading."""
        return {
            "mode": self.mode,
            "num_classes": self.num_classes,
            "rgb_backbone": self.rgb_encoder.backbone_name if self.rgb_encoder is not None else "resnet18",
            "rgb_pretrained": self.rgb_encoder.pretrained if self.rgb_encoder is not None else True,
            "freeze_rgb_backbone": self.rgb_encoder.freeze_backbone if self.rgb_encoder is not None else False,
            "rgb_feature_dim": self.rgb_encoder.feature_dim if self.rgb_encoder is not None else 512,
            "rgb_dropout": self._rgb_dropout,
            "pose_joint_hidden": self._pose_joint_hidden,
            "pose_frame_dim": self._pose_frame_dim,
            "pose_dropout": self._pose_dropout,
            "pose_joint_encoder_type": (
                self.pose_encoder.joint_encoder_type if self.pose_encoder is not None else "mlp"
            ),
            "num_keypoints": self.num_keypoints,
            "pose_input_dim": self.pose_input_dim,
            "temporal_hidden": (
                self.rgb_temporal.hidden_dim
                if self.rgb_temporal is not None
                else self.pose_encoder.temporal.hidden_dim  # type: ignore[union-attr]
            ),
            "temporal_layers": (
                self.rgb_temporal.num_layers
                if self.rgb_temporal is not None
                else self.pose_encoder.temporal.num_layers  # type: ignore[union-attr]
            ),
            "temporal_dropout": self._temporal_dropout,
            "temporal_bidirectional": (
                self.rgb_temporal.bidirectional
                if self.rgb_temporal is not None
                else self.pose_encoder.temporal.bidirectional  # type: ignore[union-attr]
            ),
            "temporal_pooling": (
                self.rgb_temporal.pooling
                if self.rgb_temporal is not None
                else self.pose_encoder.temporal.pooling  # type: ignore[union-attr]
            ),
            "fusion_strategy": self.fusion_strategy,
            "fusion_dim": (
                getattr(self.fusion, "out_dim", 512) if self.fusion is not None else 512
            ),
            "fusion_attention_heads": self._fusion_attention_heads,
            "fusion_dropout": self._fusion_dropout,
            "classifier_hidden": self._classifier_hidden,
            "classifier_dropout": self._classifier_dropout,
        }

    def parameter_count(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": int(total), "trainable": int(trainable)}


def build_model(
    config: Mapping[str, Any],
    mode: str,
    num_classes: int | None = None,
    pretrained_override: bool | None = None,
) -> HARModel:
    model_cfg = dict(config.get("model", {}))
    if num_classes is None:
        num_classes = int(config.get("dataset", {}).get("num_classes", 101))
    pretrained = model_cfg.get("rgb_pretrained", True) if pretrained_override is None else pretrained_override
    return HARModel(
        mode=mode,
        num_classes=int(num_classes),
        rgb_backbone=model_cfg.get("rgb_backbone", "resnet18"),
        rgb_pretrained=bool(pretrained),
        freeze_rgb_backbone=bool(model_cfg.get("freeze_rgb_backbone", False)),
        rgb_feature_dim=int(model_cfg.get("rgb_feature_dim", 512)),
        rgb_dropout=float(model_cfg.get("rgb_dropout", 0.2)),
        pose_joint_hidden=int(model_cfg.get("pose_joint_hidden", 64)),
        pose_frame_dim=int(model_cfg.get("pose_frame_dim", 256)),
        pose_dropout=float(model_cfg.get("pose_dropout", 0.3)),
        pose_joint_encoder_type=str(model_cfg.get("pose_joint_encoder_type", "mlp")),
        num_keypoints=int(config.get("data", {}).get("num_keypoints", 17)),
        pose_input_dim=int(config.get("data", {}).get("pose_input_dim", 3)),
        temporal_hidden=int(model_cfg.get("temporal_hidden", 256)),
        temporal_layers=int(model_cfg.get("temporal_layers", 2)),
        temporal_dropout=float(model_cfg.get("temporal_dropout", 0.3)),
        temporal_bidirectional=bool(model_cfg.get("temporal_bidirectional", True)),
        temporal_pooling=str(model_cfg.get("temporal_pooling", "attention")),
        fusion_strategy=str(model_cfg.get("fusion_strategy", "attention")),
        fusion_dim=int(model_cfg.get("fusion_dim", 512)),
        fusion_attention_heads=int(model_cfg.get("fusion_attention_heads", 4)),
        fusion_dropout=float(model_cfg.get("fusion_dropout", 0.4)),
        classifier_hidden=int(model_cfg.get("classifier_hidden", 256)),
        classifier_dropout=float(model_cfg.get("classifier_dropout", 0.4)),
    )
