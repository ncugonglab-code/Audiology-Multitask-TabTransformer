from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class PreprocessingLeakageError(ValueError):
    pass


@dataclass(frozen=True)
class TransformedFeatures:
    values: np.ndarray
    observed_mask: np.ndarray


class NumericPreprocessor:
    def __init__(self, feature_columns: Sequence[str]) -> None:
        if not feature_columns or len(set(feature_columns)) != len(feature_columns):
            raise ValueError("feature_columns must be non-empty and unique")
        self.feature_columns = tuple(feature_columns)
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.scaler = StandardScaler()
        self.fit_row_hash: str | None = None
        self._fitted = False

    def _numeric_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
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
    ) -> NumericPreprocessor:
        if split_name not in {"train", "train_validation_refit"}:
            raise PreprocessingLeakageError(
                "Preprocessor may only fit on train during selection or on the locked "
                f"train+validation refit set, received {split_name!r}"
            )
        numeric = self._numeric_frame(frame)
        imputed = self.imputer.fit_transform(numeric)
        self.scaler.fit(imputed)
        keys = list(frame.index if row_keys is None else row_keys)
        if len(keys) != len(frame):
            raise ValueError("row_keys length must match frame")
        self.fit_row_hash = sha256("\n".join(map(str, keys)).encode("utf-8")).hexdigest()
        self._fitted = True
        return self

    def transform(self, frame: pd.DataFrame) -> TransformedFeatures:
        if not self._fitted:
            raise RuntimeError("NumericPreprocessor must be fitted before transform")
        numeric = self._numeric_frame(frame)
        observed = numeric.notna().to_numpy(dtype=bool)
        imputed = self.imputer.transform(numeric)
        values = self.scaler.transform(imputed).astype(np.float32)
        return TransformedFeatures(values=values, observed_mask=observed)

    def fit_transform(
        self,
        frame: pd.DataFrame,
        *,
        split_name: str,
        row_keys: Sequence[object] | None = None,
    ) -> TransformedFeatures:
        return self.fit(frame, split_name=split_name, row_keys=row_keys).transform(frame)

    def state_dict(self) -> dict[str, object]:
        if not self._fitted:
            raise RuntimeError("Cannot serialize an unfitted preprocessor")
        return {
            "feature_columns": list(self.feature_columns),
            "imputer_statistics": self.imputer.statistics_.tolist(),
            "scaler_mean": self.scaler.mean_.tolist(),
            "scaler_scale": self.scaler.scale_.tolist(),
            "fit_row_hash": self.fit_row_hash,
        }
