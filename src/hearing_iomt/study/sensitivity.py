from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

from hearing_iomt.data.labels import LabelProvenance
from hearing_iomt.data.provenance import file_sha256
from hearing_iomt.data.splits import PatientSplitResult
from hearing_iomt.study.joint_runner import load_completed_joint_study, run_joint_multitask_study


def _archive_incomplete_checkpoint(run_root: Path, *, suite_root: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    archive_root = suite_root / "_interrupted_checkpoints"
    archive_root.mkdir(parents=True, exist_ok=True)
    destination = archive_root / f"{run_root.name}_{timestamp}"
    run_root.rename(destination)
    print(
        f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] "
        f"archived incomplete sensitivity checkpoint: {run_root.name} -> {destination.name}",
        flush=True,
    )
    return destination


def one_factor_sensitivity_grid(
    base_parameters: Mapping[str, object],
    axes: Mapping[str, Sequence[object]],
) -> dict[str, dict[str, object]]:
    if not axes or any(not values for values in axes.values()):
        raise ValueError("every sensitivity axis requires at least one value")
    unknown = set(axes) - set(base_parameters)
    if unknown:
        raise ValueError(f"sensitivity axes are absent from base parameters: {sorted(unknown)}")
    grid = {"reference": dict(base_parameters)}
    for name in sorted(axes):
        for index, value in enumerate(axes[name]):
            if value == base_parameters[name]:
                continue
            grid[f"{name}__{index}"] = {**base_parameters, name: value}
    if len(grid) == 1:
        raise ValueError("sensitivity axes contain no value different from the reference")
    return grid


def run_joint_sensitivity_suite(
    output_root: str | Path,
    *,
    frame: pd.DataFrame,
    split: PatientSplitResult,
    feature_columns: Sequence[str],
    class_names_by_head: Mapping[str, Sequence[str]],
    provenance_by_head: Mapping[str, LabelProvenance],
    parameter_grid: Mapping[str, Mapping[str, object]],
    random_state: int,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-4,
    batch_size: int = 64,
    max_epochs: int = 100,
    patience: int = 10,
    loss_name: str = "cross_entropy",
    focal_gamma: float = 2.0,
    head_weights: Mapping[str, float] | None = None,
    class_weights: Mapping[str, Sequence[float]] | None = None,
    device: torch.device | None = None,
    bootstrap_replicates: int = 1000,
    resume: bool = False,
) -> Path:
    root = Path(output_root)
    if root.exists() and any(root.iterdir()) and not resume:
        raise FileExistsError("sensitivity output directory must be new or empty")
    if "reference" not in parameter_grid or len(parameter_grid) < 2:
        raise ValueError("parameter_grid requires reference and at least one variation")
    root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    parameter_total = len(parameter_grid)
    for parameter_index, (name, parameters) in enumerate(parameter_grid.items(), start=1):
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        print(
            f"[{timestamp}] sensitivity {parameter_index}/{parameter_total} started: "
            f"condition={name}",
            flush=True,
        )
        architecture = dict(parameters)
        condition_learning_rate = float(architecture.pop("learning_rate", learning_rate))
        condition_weight_decay = float(architecture.pop("weight_decay", weight_decay))
        run_root = root / name
        run = None
        if resume and run_root.exists() and any(run_root.iterdir()):
            try:
                run = load_completed_joint_study(
                    run_root,
                    frame=frame,
                    split=split,
                    feature_columns=feature_columns,
                    class_names_by_head=class_names_by_head,
                    device=device,
                )
            except RuntimeError as exc:
                message = str(exc)
                resumable_incomplete = (
                    message.startswith("incomplete joint checkpoint:")
                    or message.startswith("missing joint evaluation checkpoint:")
                )
                if not resumable_incomplete:
                    raise
                _archive_incomplete_checkpoint(run_root, suite_root=root)
                run = None
            if run is not None:
                training = json.loads(run.training_path.read_text(encoding="utf-8"))
                expected = {
                    "model_parameters": architecture,
                    "learning_rate": condition_learning_rate,
                    "weight_decay": condition_weight_decay,
                    "random_state": int(random_state),
                    "candidate_count": 1,
                    "test_used_for_selection": False,
                }
                actual = {key: training.get(key) for key in expected}
                if actual != expected:
                    raise RuntimeError(
                        "completed sensitivity checkpoint does not match the frozen "
                        f"condition: {run_root}"
                    )
                print(
                    f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] "
                    f"sensitivity resumed from verified checkpoint: condition={name}",
                    flush=True,
                )
        if run is None:
            run = run_joint_multitask_study(
                run_root,
                frame=frame,
                split=split,
                feature_columns=feature_columns,
                class_names_by_head=class_names_by_head,
                provenance_by_head=provenance_by_head,
                random_state=random_state,
                model_parameters=architecture,
                learning_rate=condition_learning_rate,
                weight_decay=condition_weight_decay,
                batch_size=batch_size,
                max_epochs=max_epochs,
                patience=patience,
                loss_name=loss_name,
                focal_gamma=focal_gamma,
                head_weights=head_weights,
                class_weights=class_weights,
                device=device,
                bootstrap_replicates=bootstrap_replicates,
            )
        records.append(
            {
                "name": name,
                "parameters": dict(parameters),
                "split_sha256": split.sha256,
                "model_sha256": file_sha256(run.model_path),
                "evaluation_manifests": [
                    str(bundle.manifest_path.relative_to(root))
                    for bundle in run.evaluations.values()
                ],
            }
        )
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        print(
            f"[{timestamp}] sensitivity {parameter_index}/{parameter_total} complete: "
            f"condition={name}",
            flush=True,
        )
    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "split_sha256": split.sha256,
                "method": "one_factor_at_a_time_around_validation_selected_model",
                "reference_parameters": dict(parameter_grid["reference"]),
                "selection_split": "validation",
                "test_used_for_hyperparameter_selection": False,
                "sensitivity_results_used_to_reselect_model": False,
                "runs": records,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest_path
