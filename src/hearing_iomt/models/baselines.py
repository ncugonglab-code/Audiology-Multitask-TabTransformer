from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC


class BaselineDependencyError(ImportError):
    pass


def make_baseline(
    name: str,
    *,
    random_state: int,
    parameters: Mapping[str, Any] | None = None,
):

    params = dict(parameters or {})
    normalized = name.strip().casefold().replace("-", "_")
    if normalized in {"rf", "random_forest", "randomforest"}:
        defaults: dict[str, Any] = {
            "n_estimators": 500,
            "class_weight": "balanced_subsample",
            "n_jobs": 1,
            "random_state": random_state,
        }
        defaults.update(params)
        return RandomForestClassifier(**defaults)
    if normalized in {"mlp", "multilayer_perceptron"}:
        defaults = {
            "hidden_layer_sizes": (128, 64),
            "early_stopping": True,
            "validation_fraction": 0.15,
            "max_iter": 500,
            "random_state": random_state,
        }
        defaults.update(params)
        return MLPClassifier(**defaults)
    if normalized in {"svm", "svc", "support_vector_machine"}:
        defaults = {
            "kernel": "rbf",
            "class_weight": "balanced",
            "probability": True,
            "random_state": random_state,
        }
        defaults.update(params)
        return SVC(**defaults)
    if normalized in {"xgb", "xgboost"}:
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise BaselineDependencyError("xgboost is required for the XGBoost baseline") from exc
        defaults = {
            "n_estimators": 500,
            "objective": "multi:softprob",
            "eval_metric": "mlogloss",
            "tree_method": "hist",
            "n_jobs": 1,
            "random_state": random_state,
        }
        defaults.update(params)
        return XGBClassifier(**defaults)
    if normalized in {"lgbm", "lightgbm"}:
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise BaselineDependencyError("lightgbm is required for the LightGBM baseline") from exc
        defaults = {
            "n_estimators": 500,
            "class_weight": "balanced",
            "verbosity": -1,
            "n_jobs": 1,
            "random_state": random_state,
        }
        defaults.update(params)
        return LGBMClassifier(**defaults)
    if normalized in {"tabnet", "pytorch_tabnet"}:
        try:
            from pytorch_tabnet.tab_model import TabNetClassifier
        except ImportError as exc:
            raise BaselineDependencyError(
                "pytorch-tabnet is required for the TabNet baseline"
            ) from exc
        defaults = {
            "seed": random_state,
            "verbose": 0,
        }
        defaults.update(params)
        return TabNetClassifier(**defaults)
    raise ValueError(f"Unknown baseline {name!r}")
