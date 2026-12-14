from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import KBinsDiscretizer
from torch import nn

from hearing_iomt.data.preprocessing import PreprocessingLeakageError


@dataclass(frozen=True)
class BinnedFeatures:
    category_ids: np.ndarray
    observed_mask: np.ndarray


class TrainOnlyQuantileBinner:

    def __init__(self, feature_columns: Sequence[str], *, n_bins: int = 16) -> None:
        if not feature_columns or len(set(feature_columns)) != len(feature_columns):
            raise ValueError("feature_columns must be non-empty and unique")
        if n_bins < 2:
            raise ValueError("n_bins must be at least two")
        self.feature_columns = tuple(feature_columns)
        self.n_bins = int(n_bins)
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.discretizer = KBinsDiscretizer(
            n_bins=n_bins,
            encode="ordinal",
            strategy="quantile",
            subsample=None,
            quantile_method="averaged_inverted_cdf",
        )
        self.fit_row_hash: str | None = None
        self.cardinalities: tuple[int, ...] | None = None

    def _frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing = set(self.feature_columns) - set(frame.columns)
        if missing:
            raise ValueError(f"Missing feature columns: {sorted(missing)}")
        return frame.loc[:, self.feature_columns].apply(pd.to_numeric, errors="coerce")

    def fit(
        self,
        frame: pd.DataFrame,
        *,
        split_name: str,
        row_keys: Sequence[object] | None = None,
    ) -> TrainOnlyQuantileBinner:
        if split_name != "train":
            raise PreprocessingLeakageError(
                f"Quantile bins may only fit on train, received {split_name!r}"
            )
        numeric = self._frame(frame)
        imputed = self.imputer.fit_transform(numeric)
        self.discretizer.fit(imputed)
        bins = tuple(int(value) for value in self.discretizer.n_bins_)
        self.cardinalities = tuple(value + 1 for value in bins)
        keys = list(frame.index if row_keys is None else row_keys)
        if len(keys) != len(frame):
            raise ValueError("row_keys length must match frame")
        self.fit_row_hash = sha256("\n".join(map(str, keys)).encode()).hexdigest()
        return self

    def transform(self, frame: pd.DataFrame) -> BinnedFeatures:
        if self.cardinalities is None:
            raise RuntimeError("TrainOnlyQuantileBinner must be fitted before transform")
        numeric = self._frame(frame)
        observed = numeric.notna().to_numpy(dtype=bool)
        imputed = self.imputer.transform(numeric)
        ids = self.discretizer.transform(imputed).astype(np.int64)
        for index, cardinality in enumerate(self.cardinalities):
            ids[~observed[:, index], index] = cardinality - 1
        return BinnedFeatures(category_ids=ids, observed_mask=observed)

    def fit_transform(
        self,
        frame: pd.DataFrame,
        *,
        split_name: str,
        row_keys: Sequence[object] | None = None,
    ) -> BinnedFeatures:
        return self.fit(frame, split_name=split_name, row_keys=row_keys).transform(frame)

    def state_dict(self) -> dict[str, Any]:
        if self.cardinalities is None or self.fit_row_hash is None:
            raise RuntimeError("Cannot serialize an unfitted quantile binner")
        return {
            "schema_version": "1.0",
            "kind": "train_only_quantile_binner",
            "feature_order": list(self.feature_columns),
            "requested_n_bins": self.n_bins,
            "effective_n_bins": [int(value) for value in self.discretizer.n_bins_],
            "cardinalities_with_missing_token": list(self.cardinalities),
            "imputer_statistics": self.imputer.statistics_.tolist(),
            "bin_edges": [edge.tolist() for edge in self.discretizer.bin_edges_],
            "fit_row_hash": self.fit_row_hash,
        }


class CategoricalTabTransformerClassifier(nn.Module):

    def __init__(
        self,
        cardinalities: Sequence[int],
        num_classes: int,
        *,
        d_model: int = 64,
        n_heads: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if not cardinalities or any(value < 2 for value in cardinalities):
            raise ValueError("every categorical feature requires at least two tokens")
        if num_classes < 2:
            raise ValueError("num_classes must be at least two")
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.cardinalities = tuple(int(value) for value in cardinalities)
        self.embeddings = nn.ModuleList(
            nn.Embedding(value, d_model) for value in self.cardinalities
        )
        self.column_embeddings = nn.Parameter(torch.empty(len(self.cardinalities), d_model))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.column_embeddings, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.output = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, num_classes))

    def forward(self, category_ids: torch.Tensor) -> torch.Tensor:
        if category_ids.ndim != 2 or category_ids.shape[1] != len(self.cardinalities):
            raise ValueError("category_ids do not match the declared feature count")
        if category_ids.dtype != torch.long:
            raise TypeError("category_ids must use torch.long")
        tokens: list[torch.Tensor] = []
        for index, (embedding, cardinality) in enumerate(
            zip(self.embeddings, self.cardinalities, strict=True)
        ):
            values = category_ids[:, index]
            if bool(((values < 0) | (values >= cardinality)).any()):
                raise ValueError(f"feature {index} contains an out-of-range category")
            tokens.append(embedding(values) + self.column_embeddings[index])
        sequence = torch.stack(tokens, dim=1)
        cls = self.cls_token.expand(category_ids.shape[0], -1, -1)
        encoded = self.encoder(torch.cat([cls, sequence], dim=1))
        return self.output(encoded[:, 0])
