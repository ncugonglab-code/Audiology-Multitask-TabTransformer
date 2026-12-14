from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.metrics import f1_score, log_loss

from hearing_iomt.models.baselines import make_baseline

from .contracts import TrainingContract


def _candidate_parts(
    name: str, parameters: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    constructor: dict[str, Any] = {}
    fit: dict[str, Any] = {}
    for key, value in parameters.items():
        if key.startswith("fit__"):
            fit[key.removeprefix("fit__")] = value
        else:
            constructor[key] = value
    normalized = name.strip().casefold().replace("-", "_")
    if fit and normalized not in {"tabnet", "pytorch_tabnet"}:
        raise ValueError("fit__ tuning parameters are currently supported only for TabNet")
    return constructor, fit


def _fit_candidate(
    estimator,
    name: str,
    x: np.ndarray,
    y: np.ndarray,
    *,
    fit_parameters: Mapping[str, Any],
    validation: tuple[np.ndarray, np.ndarray] | None,
) -> None:
    normalized = name.strip().casefold().replace("-", "_")
    if normalized not in {"tabnet", "pytorch_tabnet"}:
        estimator.fit(x, y)
        return
    options = dict(fit_parameters)
    if validation is not None:
        from pytorch_tabnet.metrics import Metric

        class CompleteClassLogLoss(Metric):

            def __init__(self) -> None:
                self._name = "complete_class_logloss"
                self._maximize = False

            def __call__(self, y_true, y_score) -> float:
                scores = np.asarray(y_score)
                return float(
                    log_loss(
                        y_true,
                        scores,
                        labels=np.arange(scores.shape[1], dtype=int),
                    )
                )

        valid_x, valid_y = validation
        options.setdefault("eval_set", [(valid_x, valid_y)])
        options.setdefault("eval_name", ["validation"])
        options.setdefault("eval_metric", [CompleteClassLogLoss])
    else:
        options["patience"] = 0
    estimator.fit(x, y, **options)


@dataclass(frozen=True)
class CandidateScore:
    parameters: Mapping[str, Any]
    validation_macro_f1: float


@dataclass(frozen=True)
class TunedClassifier:
    name: str
    estimator: ClassifierMixin
    selected_parameters: Mapping[str, Any]
    candidates: tuple[CandidateScore, ...]
    split_sha256: str
    refit_rows: int


def assert_equal_tuning_budget(candidate_sets: Mapping[str, Sequence[object]]) -> int:

    if not candidate_sets:
        raise ValueError("at least one model candidate set is required")
    budgets = {name: len(values) for name, values in candidate_sets.items()}
    if any(value < 1 for value in budgets.values()):
        raise ValueError(f"every model needs at least one candidate: {budgets}")
    if len(set(budgets.values())) != 1:
        raise ValueError(f"tuning budgets differ across models: {budgets}")
    return next(iter(budgets.values()))


def tune_sklearn_classifier(
    name: str,
    parameter_candidates: Sequence[Mapping[str, Any]],
    *,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    contract: TrainingContract,
    random_state: int,
    refit_on_train_validation: bool = True,
) -> TunedClassifier:

    contract.require_tuning_split("validation")
    if not parameter_candidates:
        raise ValueError("parameter_candidates must not be empty")
    train_x = np.asarray(x_train)
    train_y = np.asarray(y_train, dtype=int)
    valid_x = np.asarray(x_validation)
    valid_y = np.asarray(y_validation, dtype=int)
    if train_x.ndim != 2 or valid_x.ndim != 2 or train_x.shape[1] != valid_x.shape[1]:
        raise ValueError("train and validation features must be aligned two-dimensional arrays")
    if len(train_x) != len(train_y) or len(valid_x) != len(valid_y):
        raise ValueError("features and labels must be row-aligned")

    records: list[CandidateScore] = []
    best_score = -1.0
    best_parameters: Mapping[str, Any] | None = None
    for parameters in parameter_candidates:
        constructor_parameters, fit_parameters = _candidate_parts(name, parameters)
        estimator = make_baseline(
            name,
            random_state=random_state,
            parameters=copy.deepcopy(constructor_parameters),
        )
        _fit_candidate(
            estimator,
            name,
            train_x,
            train_y,
            fit_parameters=fit_parameters,
            validation=(valid_x, valid_y),
        )
        prediction = estimator.predict(valid_x)
        score = float(f1_score(valid_y, prediction, average="macro", zero_division=0))
        records.append(CandidateScore(dict(parameters), score))
        if score > best_score:
            best_score = score
            best_parameters = dict(parameters)
    assert best_parameters is not None

    constructor_parameters, fit_parameters = _candidate_parts(name, best_parameters)
    selected = make_baseline(
        name,
        random_state=random_state,
        parameters=copy.deepcopy(constructor_parameters),
    )
    if refit_on_train_validation:
        fit_x = np.concatenate([train_x, valid_x], axis=0)
        fit_y = np.concatenate([train_y, valid_y], axis=0)
    else:
        fit_x, fit_y = train_x, train_y
    _fit_candidate(
        selected,
        name,
        fit_x,
        fit_y,
        fit_parameters=fit_parameters,
        validation=None,
    )
    return TunedClassifier(
        name=name,
        estimator=selected,
        selected_parameters=best_parameters,
        candidates=tuple(records),
        split_sha256=contract.split_sha256,
        refit_rows=len(fit_y),
    )
