from __future__ import annotations

import torch
from torch import nn


class OriginalNumericTabTransformerBackbone(nn.Module):

    def __init__(
        self,
        num_features: int,
        *,
        d_model: int = 128,
        n_heads: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        if num_features < 1:
            raise ValueError("num_features must be positive")
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if num_layers < 1 and use_attention:
            raise ValueError("num_layers must be positive when attention is enabled")
        self.num_features = num_features
        self.d_model = d_model
        self.n_heads = n_heads
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = float(dropout)
        self.use_attention = use_attention

        self.feature_embedders = nn.ModuleList([nn.Linear(1, d_model) for _ in range(num_features)])

        # This flag controls the entire encoder, including its feed-forward and normalization layers.
        if use_attention:
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
            )
            self.encoder: nn.Module | None = nn.TransformerEncoder(layer, num_layers=num_layers)
        else:
            self.encoder = None

    def forward(
        self,
        values: torch.Tensor,
        observed_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if values.ndim != 2 or values.shape[1] != self.num_features:
            raise ValueError(f"Expected [batch,{self.num_features}], got {tuple(values.shape)}")
        if observed_mask is None:
            observed_mask = torch.ones_like(values, dtype=torch.bool)
        if observed_mask.shape != values.shape:
            raise ValueError("observed_mask must have the same shape as values")
        observed_mask = observed_mask.to(device=values.device, dtype=torch.bool)

        tokens = torch.stack(
            [
                embedder(values[:, index : index + 1])
                for index, embedder in enumerate(self.feature_embedders)
            ],
            dim=1,
        )
        tokens = tokens.masked_fill(~observed_mask.unsqueeze(-1), 0.0)

        effective_mask = observed_mask.clone()
        all_missing = ~effective_mask.any(dim=1)
        if bool(all_missing.any()):
            effective_mask[all_missing, 0] = True

        if self.use_attention:
            assert self.encoder is not None
            encoded = self.encoder(tokens, src_key_padding_mask=~effective_mask)
        else:
            # Pool the projected tokens directly, keeping the same feature mask.
            encoded = tokens
        encoded = encoded.masked_fill(~effective_mask.unsqueeze(-1), 0.0)
        denominator = effective_mask.sum(dim=1, keepdim=True).clamp_min(1)
        return encoded.sum(dim=1) / denominator


NumericFeatureTransformer = OriginalNumericTabTransformerBackbone
