"""Pose branch: per-joint encoder + BiLSTM + temporal attention.

The joint encoder is intentionally replaceable. A GCN can be added later by
implementing the same ``forward([B, T, 17, 3]) -> [B, T, frame_dim]`` contract
and registering it in ``build_joint_encoder``.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .lstm import TemporalEncoder


class PoseJointEncoder(nn.Module):
    """Shared per-joint MLP with learnable joint embeddings."""

    def __init__(
        self,
        num_keypoints: int = 17,
        input_dim: int = 3,
        joint_hidden: int = 64,
        frame_dim: int = 256,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.num_keypoints = int(num_keypoints)
        self.input_dim = int(input_dim)
        self.joint_hidden = int(joint_hidden)
        self.frame_dim = int(frame_dim)
        self.joint_mlp = nn.Sequential(
            nn.Linear(self.input_dim, self.joint_hidden),
            nn.GELU(),
            nn.Linear(self.joint_hidden, self.joint_hidden),
        )
        self.joint_embedding = nn.Parameter(
            torch.zeros(1, 1, self.num_keypoints, self.joint_hidden)
        )
        nn.init.trunc_normal_(self.joint_embedding, std=0.02)
        self.frame_projection = nn.Sequential(
            nn.Linear(self.num_keypoints * self.joint_hidden, self.frame_dim),
            nn.LayerNorm(self.frame_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )

    def forward(self, pose: torch.Tensor) -> torch.Tensor:
        if pose.ndim != 4:
            raise ValueError(f"pose must be [B, T, 17, 3], got {tuple(pose.shape)}")
        if pose.shape[2] != self.num_keypoints:
            raise ValueError(f"Expected {self.num_keypoints} keypoints, got {pose.shape[2]}")
        confidence = pose[..., 2:3]
        valid_joint = (confidence > 0).to(dtype=pose.dtype)
        joint_features = self.joint_mlp(pose[..., : self.input_dim])
        joint_features = (joint_features + self.joint_embedding) * valid_joint
        frame_valid = valid_joint.amax(dim=2)  # [B, T, 1]
        batch, time = pose.shape[:2]
        flattened = joint_features.reshape(batch, time, self.num_keypoints * self.joint_hidden)
        encoded = self.frame_projection(flattened)
        return encoded * frame_valid


class PoseEncoder(nn.Module):
    """Encode ``[B, T, 17, 3]`` into a temporal pose representation."""

    def __init__(
        self,
        num_keypoints: int = 17,
        input_dim: int = 3,
        joint_hidden: int = 64,
        frame_dim: int = 256,
        dropout: float = 0.3,
        temporal_hidden: int = 256,
        temporal_layers: int = 2,
        temporal_dropout: float = 0.3,
        temporal_bidirectional: bool = True,
        temporal_pooling: str = "attention",
        joint_encoder_type: str = "mlp",
    ) -> None:
        super().__init__()
        self.num_keypoints = int(num_keypoints)
        self.input_dim = int(input_dim)
        self.frame_dim = int(frame_dim)
        self.joint_encoder_type = joint_encoder_type
        self.joint_encoder = build_joint_encoder(
            joint_encoder_type,
            num_keypoints=self.num_keypoints,
            input_dim=self.input_dim,
            joint_hidden=joint_hidden,
            frame_dim=frame_dim,
            dropout=dropout,
        )
        self.temporal = TemporalEncoder(
            input_dim=frame_dim,
            hidden_dim=temporal_hidden,
            num_layers=temporal_layers,
            dropout=temporal_dropout,
            bidirectional=temporal_bidirectional,
            pooling=temporal_pooling,
        )
        self.output_dim = self.temporal.output_dim

    def forward(
        self,
        pose: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        joint_features = self.joint_encoder(pose)
        confidence = pose[..., 2]
        detected = confidence.amax(dim=2) > 0
        if frame_mask is not None:
            detected = detected & frame_mask.to(dtype=torch.bool, device=pose.device)
        pooled, weights, _ = self.temporal(joint_features, detected)
        return pooled, weights

    def config(self) -> dict[str, Any]:
        return {
            "num_keypoints": self.num_keypoints,
            "input_dim": self.input_dim,
            "frame_dim": self.frame_dim,
            "joint_encoder_type": self.joint_encoder_type,
        }


def build_joint_encoder(
    encoder_type: str,
    *,
    num_keypoints: int = 17,
    input_dim: int = 3,
    joint_hidden: int = 64,
    frame_dim: int = 256,
    dropout: float = 0.3,
) -> nn.Module:
    if encoder_type == "mlp":
        return PoseJointEncoder(
            num_keypoints=num_keypoints,
            input_dim=input_dim,
            joint_hidden=joint_hidden,
            frame_dim=frame_dim,
            dropout=dropout,
        )
    if encoder_type == "gcn":
        raise NotImplementedError(
            "The GCN joint encoder is reserved for a future experiment. Implement a module "
            "with the same [B, T, 17, 3] -> [B, T, frame_dim] contract and register it here."
        )
    raise ValueError(f"Unknown pose joint encoder: {encoder_type!r}")
