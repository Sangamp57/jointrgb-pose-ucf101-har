"""Configurable BiLSTM temporal encoder."""

from __future__ import annotations

import torch
from torch import nn

from .attention import TemporalAttention


class TemporalEncoder(nn.Module):
    """BiLSTM followed by attention, mean or max temporal pooling.

    Returns a pooled video representation, the per-timestep BiLSTM output and
    the attention weights (or None for non-attention pooling).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
        pooling: str = "attention",
        projection_dim: int | None = None,
    ) -> None:
        super().__init__()
        if pooling not in {"attention", "mean", "max"}:
            raise ValueError("pooling must be 'attention', 'mean' or 'max'.")
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.bidirectional = bool(bidirectional)
        self.pooling = pooling
        self.output_dim = self.hidden_dim * (2 if self.bidirectional else 1)

        self.input_norm = nn.LayerNorm(self.input_dim)
        self.lstm = nn.LSTM(
            input_size=self.input_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=float(dropout) if self.num_layers > 1 else 0.0,
            bidirectional=self.bidirectional,
        )
        self.output_norm = nn.LayerNorm(self.output_dim)
        self.attention = (
            TemporalAttention(self.output_dim) if self.pooling == "attention" else None
        )
        if projection_dim is not None and int(projection_dim) != self.output_dim:
            self.projection: nn.Module = nn.Sequential(
                nn.Linear(self.output_dim, int(projection_dim)),
                nn.GELU(),
            )
            self.output_dim = int(projection_dim)
        else:
            self.projection = nn.Identity()

    def forward(
        self,
        sequence: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Encode ``[B, T, D_in]``.

        Returns:
            pooled ``[B, D_out]``, attention weights or None, sequence ``[B, T, D_out]``.
        """
        if sequence.ndim != 3:
            raise ValueError(f"sequence must be [B, T, D], got {tuple(sequence.shape)}")
        x = self.input_norm(sequence)
        outputs, _ = self.lstm(x)
        outputs = self.output_norm(outputs)
        if mask is not None:
            valid = mask.to(dtype=torch.bool, device=outputs.device)
        else:
            valid = torch.ones(outputs.shape[:2], dtype=torch.bool, device=outputs.device)

        weights: torch.Tensor | None = None
        if self.pooling == "attention":
            assert self.attention is not None
            pooled, weights = self.attention(outputs, valid)
        elif self.pooling == "mean":
            weights_f = valid.to(dtype=outputs.dtype).unsqueeze(-1)
            pooled = (outputs * weights_f).sum(dim=1) / weights_f.sum(dim=1).clamp_min(1.0)
            has_any = valid.any(dim=1, keepdim=True)
            pooled = torch.where(has_any, pooled, torch.zeros_like(pooled))
        else:
            masked = outputs.masked_fill(~valid.unsqueeze(-1), torch.finfo(outputs.dtype).min)
            pooled = masked.max(dim=1).values
            has_any = valid.any(dim=1, keepdim=True)
            pooled = torch.where(has_any, pooled, torch.zeros_like(pooled))
        pooled = self.projection(pooled)
        return pooled, weights, outputs
