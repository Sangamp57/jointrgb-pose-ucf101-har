"""Temporal attention pooling with missing-frame masking."""

from __future__ import annotations

import torch
from torch import nn


class TemporalAttention(nn.Module):
    """Additive attention over a temporal feature sequence.

    Args:
        hidden_dim: Feature size of each timestep.
        attention_dim: Internal bottleneck size (defaults to hidden_dim // 2).
    """

    def __init__(self, hidden_dim: int, attention_dim: int | None = None) -> None:
        super().__init__()
        attention_dim = attention_dim or max(16, hidden_dim // 2)
        self.score = nn.Sequential(
            nn.Linear(hidden_dim, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, 1, bias=False),
        )

    def forward(
        self,
        sequence: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool ``[B, T, D]`` into ``[B, D]``.

        Args:
            sequence: Temporal features.
            mask: Optional boolean/0-1 tensor of shape ``[B, T]``. Invalid
                timesteps receive zero attention. If every timestep is invalid,
                the pooled vector is zero rather than NaN.

        Returns:
            pooled: ``[B, D]``
            weights: ``[B, T]``
        """
        if sequence.ndim != 3:
            raise ValueError(f"sequence must be [B, T, D], got {tuple(sequence.shape)}")
        scores = self.score(sequence).squeeze(-1)  # [B, T]
        if mask is not None:
            if mask.ndim != 2 or mask.shape != sequence.shape[:2]:
                raise ValueError(f"mask must be [B, T]={tuple(sequence.shape[:2])}, got {tuple(mask.shape)}")
            valid = mask.to(dtype=torch.bool, device=sequence.device)
            scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        else:
            valid = torch.ones(sequence.shape[:2], dtype=torch.bool, device=sequence.device)
        weights = torch.softmax(scores, dim=1)
        # A fully missing sequence has no meaningful attention mass.
        has_any = valid.any(dim=1, keepdim=True)
        weights = torch.where(has_any, weights, torch.zeros_like(weights))
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        pooled = torch.sum(sequence * weights.unsqueeze(-1), dim=1)
        return pooled, weights
