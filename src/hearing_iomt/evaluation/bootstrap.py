from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .metrics import evaluate_multiclass


def patient_bootstrap_confidence_intervals(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    y_probability: np.ndarray,
    patient_ids: Sequence[object] | np.ndarray,
    *,
    class_names: Sequence[str],
    n_bootstraps: int = 1000,
    confidence_level: float = 0.95,
    random_state: int = 20260910,
) -> pd.DataFrame:

    true = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    probability = np.asarray(y_probability, dtype=float)
    patients = np.asarray(patient_ids).astype(str)
    if len(true) != len(pred) or len(true) != len(patients):
        raise ValueError("y_true, y_pred, and patient_ids must be aligned")
    if probability.shape != (len(true), len(class_names)):
        raise ValueError("Probability shape does not match class contract")
    if n_bootstraps < 2 or not 0 < confidence_level < 1:
        raise ValueError("Invalid bootstrap configuration")

    unique_patients = np.unique(patients)
    if len(unique_patients) < 2:
        raise ValueError("At least two patients are required for a confidence interval")
    row_indices = {patient: np.flatnonzero(patients == patient) for patient in unique_patients}
    rng = np.random.default_rng(random_state)
    records: list[dict[str, object]] = []
    for replicate in range(n_bootstraps):
        sampled = rng.choice(unique_patients, size=len(unique_patients), replace=True)
        indices = np.concatenate([row_indices[patient] for patient in sampled])
        result = evaluate_multiclass(
            true[indices],
            pred[indices],
            probability[indices],
            class_names=class_names,
        )
        for metric, value in result.overall.iloc[0].items():
            if metric != "sample_count":
                records.append(
                    {
                        "scope": "overall",
                        "class_name": None,
                        "metric": metric,
                        "replicate": replicate,
                        "value": value,
                    }
                )
        for row in result.per_class.to_dict("records"):
            for metric in (
                "sensitivity",
                "specificity",
                "precision",
                "f1",
                "auc_ovr",
            ):
                records.append(
                    {
                        "scope": "per_class",
                        "class_name": row["class_name"],
                        "metric": metric,
                        "replicate": replicate,
                        "value": row[metric],
                    }
                )
    samples = pd.DataFrame(records)
    alpha = (1.0 - confidence_level) / 2.0
    rows: list[dict[str, object]] = []
    for keys, part in samples.groupby(
        ["scope", "class_name", "metric"], dropna=False, observed=True
    ):
        valid = pd.to_numeric(part["value"], errors="coerce").dropna()
        rows.append(
            {
                "scope": keys[0],
                "class_name": keys[1],
                "metric": keys[2],
                "ci_lower": float(valid.quantile(alpha)) if len(valid) else float("nan"),
                "ci_upper": float(valid.quantile(1.0 - alpha)) if len(valid) else float("nan"),
                "valid_replicates": len(valid),
                "requested_replicates": n_bootstraps,
                "confidence_level": confidence_level,
            }
        )
    return pd.DataFrame(rows)
