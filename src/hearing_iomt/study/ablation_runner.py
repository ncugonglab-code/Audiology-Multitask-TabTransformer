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
from hearing_iomt.evaluation.ablation import AblationPlan
from hearing_iomt.study.joint_runner import (
    JointStudyRun,
    load_completed_joint_study,
    run_joint_multitask_study,
)


def _archive_incomplete_checkpoint(run_root: Path, *, suite_root: Path) -> Path:

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    relative = "__".join(run_root.relative_to(suite_root).parts)
    archive_root = suite_root / "_interrupted_checkpoints"
    archive_root.mkdir(parents=True, exist_ok=True)
    destination = archive_root / f"{relative}_{timestamp}"
    run_root.rename(destination)
    print(
        f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] "
        f"archived incomplete ablation checkpoint: {run_root.name} -> {destination.name}",
        flush=True,
    )
    return destination


def _resume_joint_run(
    run_root: Path,
    *,
    suite_root: Path,
    frame: pd.DataFrame,
    split: PatientSplitResult,
    feature_columns: Sequence[str],
    class_names_by_head: Mapping[str, Sequence[str]],
    expected_parameters: Mapping[str, object],
    expected_learning_rate: float,
    expected_weight_decay: float,
    expected_random_state: int,
    device: torch.device | None,
) -> JointStudyRun | None:

    if not run_root.exists() or not any(run_root.iterdir()):
        return None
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
        _archive_incomplete_checkpoint(run_root, suite_root=suite_root)
        return None
    if run is None:
        return None
    training = json.loads(run.training_path.read_text(encoding="utf-8"))
    expected = {
        "model_parameters": dict(expected_parameters),
        "learning_rate": float(expected_learning_rate),
        "weight_decay": float(expected_weight_decay),
        "random_state": int(expected_random_state),
        "candidate_count": 1,
        "test_used_for_selection": False,
    }
    actual = {key: training.get(key) for key in expected}
    if actual != expected:
        raise RuntimeError(
            f"completed ablation checkpoint does not match the frozen run contract: {run_root}"
        )
    return run


def run_joint_ablation_suite(
    output_root: str | Path,
    *,
    frame: pd.DataFrame,
    split: PatientSplitResult,
    plan: AblationPlan,
    feature_groups: Mapping[str, Sequence[str]],
    class_names_by_head: Mapping[str, Sequence[str]],
    provenance_by_head: Mapping[str, LabelProvenance],
    random_state: int,
    model_parameters: Mapping[str, object] | None = None,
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
        raise FileExistsError("ablation output directory must be new or empty")
    if any(spec.split_sha256 != split.sha256 for spec in plan.specs):
        raise ValueError("every ablation spec must use the supplied immutable split")
    root.mkdir(parents=True, exist_ok=True)
    base_parameters = dict(model_parameters or {})
    rows: list[dict[str, object]] = []
    spec_total = len(plan.specs)
    for spec_index, spec in enumerate(plan.specs, start=1):
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        print(
            f"[{timestamp}] ablation {spec_index}/{spec_total} started: condition={spec.name}",
            flush=True,
        )
        columns = [
            column for group in sorted(spec.feature_groups) for column in feature_groups[group]
        ]
        if not columns or len(columns) != len(set(columns)):
            raise ValueError(f"{spec.name}: feature columns must be non-empty and unique")
        parameters = {**base_parameters, "use_attention": spec.attention_enabled}
        run_root = root / spec.name
        evaluation_manifests: list[str] = []
        model_hashes: list[str] = []
        eligible_rows_by_head: dict[str, int] = {}
        if spec.joint_mtl:
            eligible_rows_by_head = {
                head: int(frame[head].notna().sum()) for head in class_names_by_head
            }
            joint_root = run_root / "joint"
            run = (
                _resume_joint_run(
                    joint_root,
                    suite_root=root,
                    frame=frame,
                    split=split,
                    feature_columns=columns,
                    class_names_by_head=class_names_by_head,
                    expected_parameters=parameters,
                    expected_learning_rate=learning_rate,
                    expected_weight_decay=weight_decay,
                    expected_random_state=random_state,
                    device=device,
                )
                if resume
                else None
            )
            if run is None:
                run = run_joint_multitask_study(
                    joint_root,
                    frame=frame,
                    split=split,
                    feature_columns=columns,
                    class_names_by_head=class_names_by_head,
                    provenance_by_head=provenance_by_head,
                    random_state=random_state,
                    model_parameters=parameters,
                    learning_rate=learning_rate,
                    weight_decay=weight_decay,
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
            else:
                print(
                    f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] "
                    f"ablation resumed from verified checkpoint: condition={spec.name}",
                    flush=True,
                )
            evaluation_manifests.extend(
                str(bundle.manifest_path.relative_to(root)) for bundle in run.evaluations.values()
            )
            model_hashes.append(file_sha256(run.model_path))
        else:
            head_total = len(class_names_by_head)
            for head_index, (head, class_names) in enumerate(class_names_by_head.items(), start=1):
                head_frame = frame.loc[frame[head].notna()].copy()
                if head_frame.empty:
                    raise ValueError(f"{spec.name}/{head}: no observed labels")
                eligible_rows_by_head[head] = len(head_frame)
                timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
                print(
                    f"[{timestamp}] single-task {head_index}/{head_total} started: "
                    f"head={head}, labelled_rows={len(head_frame)}",
                    flush=True,
                )
                single_root = run_root / "single" / head
                run = (
                    _resume_joint_run(
                        single_root,
                        suite_root=root,
                        frame=head_frame,
                        split=split,
                        feature_columns=columns,
                        class_names_by_head={head: class_names},
                        expected_parameters=parameters,
                        expected_learning_rate=learning_rate,
                        expected_weight_decay=weight_decay,
                        expected_random_state=random_state,
                        device=device,
                    )
                    if resume
                    else None
                )
                if run is None:
                    run = run_joint_multitask_study(
                        single_root,
                        frame=head_frame,
                        split=split,
                        feature_columns=columns,
                        class_names_by_head={head: class_names},
                        provenance_by_head={head: provenance_by_head[head]},
                        random_state=random_state,
                        model_parameters=parameters,
                        learning_rate=learning_rate,
                        weight_decay=weight_decay,
                        batch_size=batch_size,
                        max_epochs=max_epochs,
                        patience=patience,
                        loss_name=loss_name,
                        focal_gamma=focal_gamma,
                        head_weights=(
                            {head: head_weights[head]}
                            if head_weights is not None and head in head_weights
                            else None
                        ),
                        class_weights=(
                            {head: class_weights[head]}
                            if class_weights is not None and head in class_weights
                            else None
                        ),
                        device=device,
                        bootstrap_replicates=bootstrap_replicates,
                    )
                else:
                    print(
                        f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] "
                        f"single-task resumed from verified checkpoint: "
                        f"condition={spec.name}, head={head}",
                        flush=True,
                    )
                evaluation_manifests.extend(
                    str(bundle.manifest_path.relative_to(root))
                    for bundle in run.evaluations.values()
                )
                model_hashes.append(file_sha256(run.model_path))
                timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
                print(
                    f"[{timestamp}] single-task {head_index}/{head_total} complete: head={head}",
                    flush=True,
                )
        rows.append(
            {
                "name": spec.name,
                "feature_groups": sorted(spec.feature_groups),
                "feature_columns": columns,
                "attention_enabled": spec.attention_enabled,
                "joint_mtl": spec.joint_mtl,
                "split_sha256": spec.split_sha256,
                "model_sha256": model_hashes,
                "evaluation_manifests": evaluation_manifests,
                "eligible_rows_by_head": eligible_rows_by_head,
            }
        )
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        print(
            f"[{timestamp}] ablation {spec_index}/{spec_total} complete: condition={spec.name}",
            flush=True,
        )
    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "split_sha256": split.sha256,
                "test_used_for_ablation_selection": False,
                "runs": rows,
                "skipped_not_applicable": dict(plan.skipped_not_applicable),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest_path
