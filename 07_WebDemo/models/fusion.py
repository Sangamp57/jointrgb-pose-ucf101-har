"""Multimodal fusion modules: feature concatenation and learned attention."""

from __future__ import annotations

import torch
from torch import nn


class ConcatFusion(nn.Module):
    """Layer-normalized concatenation followed by an MLP."""

    def __init__(self, rgb_dim: int, pose_dim: int, out_dim: int, dropout: float = 0.4) -> None:
        super().__init__()
        self.rgb_norm = nn.LayerNorm(int(rgb_dim))
        self.pose_norm = nn.LayerNorm(int(pose_dim))
        self.mlp = nn.Sequential(
            nn.Linear(int(rgb_dim) + int(pose_dim), int(out_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.LayerNorm(int(out_dim)),
        )
        self.out_dim = int(out_dim)

    def forward(
        self, rgb_features: torch.Tensor, pose_features: torch.Tensor
    ) -> tuple[torch.Tensor, None]:
        fused = torch.cat([self.rgb_norm(rgb_features), self.pose_norm(pose_features)], dim=-1)
        return self.mlp(fused), None


class AttentionFusion(nn.Module):
    """Self-attention over two modality tokens (RGB, pose)."""

    def __init__(
        self,
        rgb_dim: int,
        pose_dim: int,
        out_dim: int,
        num_heads: int = 4,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        if int(out_dim) % int(num_heads) != 0:
            raise ValueError(
                f"fusion_dim ({out_dim}) must be divisible by fusion_attention_heads ({num_heads})."
            )
        self.out_dim = int(out_dim)
        self.rgb_projection = nn.Sequential(
            nn.Linear(int(rgb_dim), int(out_dim)),
            nn.LayerNorm(int(out_dim)),
            nn.GELU(),
        )
        self.pose_projection = nn.Sequential(
            nn.Linear(int(pose_dim), int(out_dim)),
            nn.LayerNorm(int(out_dim)),
            nn.GELU(),
        )
        self.attention = nn.MultiheadAttention(
            embed_dim=int(out_dim),
            num_heads=int(num_heads),
            dropout=float(dropout),
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(int(out_dim))
        self.norm2 = nn.LayerNorm(int(out_dim))
        self.dropout = nn.Dropout(float(dropout))
        self.feed_forward = nn.Sequential(
            nn.Linear(int(out_dim) * 2, int(out_dim) * 2),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(out_dim) * 2, int(out_dim)),
            nn.LayerNorm(int(out_dim)),
        )

    def forward(
        self, rgb_features: torch.Tensor, pose_features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rgb_token = self.rgb_projection(rgb_features).unsqueeze(1)
        pose_token = self.pose_projection(pose_features).unsqueeze(1)
        tokens = torch.cat([rgb_token, pose_token], dim=1)  # [B, 2, D]
        attended, weights = self.attention(
            tokens, tokens, tokens, need_weights=True, average_attn_weights=True
        )
        tokens = self.norm1(tokens + self.dropout(attended))
        fused = self.feed_forward(tokens.flatten(1))
        fused = self.norm2(fused)
        return fused, weights


def build_fusion(
    strategy: str,
    rgb_dim: int,
    pose_dim: int,
    out_dim: int,
    num_heads: int = 4,
    dropout: float = 0.4,
) -> nn.Module:
    if strategy == "concat":
        return ConcatFusion(rgb_dim, pose_dim, out_dim, dropout)
    if strategy == "attention":
        return AttentionFusion(rgb_dim, pose_dim, out_dim, num_heads, dropout)
    raise ValueError(f"Unknown fusion strategy: {strategy!r}")
