from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from hearing_iomt.data.provenance import file_sha256

from .bootstrap import patient_bootstrap_confidence_intervals
from .explainability import OPAQUE_KEY
from .metrics import evaluate_multiclass


@dataclass(frozen=True)
class EvaluationBundle:
    root: Path
    manifest_path: Path
    artifact_hashes: dict[str, str]


def write_evaluation_bundle(
    output_root: str | Path,
    *,
    run_id: str,
    task: str,
    model_name: str,
    split_sha256: str,
    model_sha256: str,
    patient_keys: Sequence[str],
    examination_keys: Sequence[str],
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    y_probability: np.ndarray,
    class_names: Sequence[str],
    bootstrap_replicates: int = 1000,
    confidence_level: float = 0.95,
    evidence_scope: str = "locked_patient_level_test",
) -> EvaluationBundle:

    root = Path(output_root)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("evaluation output directory must be new or empty")
    if len(split_sha256) != 64 or len(model_sha256) != 64:
        raise ValueError("split and model SHA-256 digests are required")
    if evidence_scope not in {
        "locked_patient_level_test",
        "external_dataset_test",
        "validation_development_only",
    }:
        raise ValueError("unsupported evidence_scope")
    if any(not OPAQUE_KEY.fullmatch(str(value)) for value in patient_keys):
        raise ValueError("patient_keys must be opaque SHA-256 values")
    if any(not OPAQUE_KEY.fullmatch(str(value)) for value in examination_keys):
        raise ValueError("examination_keys must be opaque SHA-256 values")

    evaluation = evaluate_multiclass(y_true, y_pred, y_probability, class_names=class_names)
    intervals = patient_bootstrap_confidence_intervals(
        y_true,
        y_pred,
        y_probability,
        patient_keys,
        class_names=class_names,
        n_bootstraps=bootstrap_replicates,
        confidence_level=confidence_level,
    )
    true = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    probability = np.asarray(y_probability, dtype=float)
    if not all(len(value) == len(true) for value in (patient_keys, examination_keys, pred)):
        raise ValueError("prediction inputs must be aligned")

    root.mkdir(parents=True, exist_ok=True)
    paths = {
        "overall_metrics.csv": root / "overall_metrics.csv",
        "per_class_metrics.csv": root / "per_class_metrics.csv",
        "confusion_matrix.csv": root / "confusion_matrix.csv",
        "confidence_intervals.csv": root / "confidence_intervals.csv",
        "predictions.csv": root / "predictions.csv",
    }
    evaluation.overall.to_csv(paths["overall_metrics.csv"], index=False)
    evaluation.per_class.to_csv(paths["per_class_metrics.csv"], index=False)
    import pandas as pd

    pd.DataFrame(evaluation.confusion_matrix, index=class_names, columns=class_names).to_csv(
        paths["confusion_matrix.csv"], index_label="actual_class"
    )
    intervals.to_csv(paths["confidence_intervals.csv"], index=False)
    prediction_table = pd.DataFrame(
        {
            "patient_key": list(patient_keys),
            "examination_key": list(examination_keys),
            "actual_class": [class_names[value] for value in true],
            "predicted_class": [class_names[value] for value in pred],
        }
    )
    for index, name in enumerate(class_names):
        prediction_table[f"probability__{name}"] = probability[:, index]
    prediction_table.to_csv(paths["predictions.csv"], index=False)
    hashes = {name: file_sha256(path) for name, path in paths.items()}
    manifest = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "task": task,
        "model_name": model_name,
        "evidence_scope": evidence_scope,
        "split_sha256": split_sha256,
        "model_sha256": model_sha256,
        "class_names": list(class_names),
        "patient_count": len(set(patient_keys)),
        "examination_count": len(set(examination_keys)),
        "row_count": len(true),
        "bootstrap_replicates": bootstrap_replicates,
        "confidence_level": confidence_level,
        "artifacts": hashes,
        "raw_identifiers_exported": False,
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return EvaluationBundle(root, manifest_path, hashes)
