from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from .numeric_transformer import OriginalNumericTabTransformerBackbone


class JointMTLClassifier(nn.Module):

    def __init__(
        self,
        backbone: OriginalNumericTabTransformerBackbone,
        head_num_classes: Mapping[str, int],
        *,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if not head_num_classes:
            raise ValueError("At least one output head is required")
        invalid = {name: count for name, count in head_num_classes.items() if count < 2}
        if invalid:
            raise ValueError(f"Every head requires at least two classes: {invalid}")
        self.backbone = backbone
        self.head_num_classes = dict(head_num_classes)
        self.head_dropout = float(dropout)
        self.heads = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.LayerNorm(backbone.d_model),
                    nn.Linear(backbone.d_model, backbone.d_model),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(backbone.d_model, count),
                )
                for name, count in self.head_num_classes.items()
            }
        )

    def forward(
        self,
        values: torch.Tensor,
        observed_mask: torch.Tensor | None = None,
        *,
        requested_heads: set[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        if requested_heads is None:
            requested_heads = set(self.heads.keys())
        unknown = requested_heads - set(self.heads.keys())
        if unknown:
            raise KeyError(f"Unknown heads: {sorted(unknown)}")
        representation = self.backbone(values, observed_mask)
        return {name: self.heads[name](representation) for name in sorted(requested_heads)}
