from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from hearing_iomt.data.labels import LabelProvenance
from hearing_iomt.data.preprocessing import NumericPreprocessor
from hearing_iomt.data.provenance import file_sha256
from hearing_iomt.data.splits import PatientSplitResult
from hearing_iomt.evaluation.reporting import EvaluationBundle, write_evaluation_bundle
from hearing_iomt.models.joint_mtl import JointMTLClassifier
from hearing_iomt.models.ft_transformer import FTTransformerBackbone
from hearing_iomt.models.numeric_transformer import OriginalNumericTabTransformerBackbone
from hearing_iomt.training.datasets import MultiTaskTensorDataset
from hearing_iomt.training.engine import (
    fit_joint_model,
    fit_joint_model_fixed_epochs,
    seed_everything,
)


@dataclass(frozen=True)
class JointStudyRun:
    model: JointMTLClassifier
    preprocessor: NumericPreprocessor
    model_path: Path
    preprocessor_path: Path
    training_path: Path
    evaluations: Mapping[str, EvaluationBundle]
    selected_parameters: Mapping[str, object]
    candidate_count: int
    refit_rows: int


def load_completed_joint_study(
    output_root: str | Path,
    *,
    frame: pd.DataFrame,
    split: PatientSplitResult,
    feature_columns: Sequence[str],
    class_names_by_head: Mapping[str, Sequence[str]],
    submitted_reference_parameters: Mapping[str, object] | None = None,
    device: torch.device | None = None,
) -> JointStudyRun | None:

    root = Path(output_root)
    model_path = root / "model.safetensors"
    preprocessor_path = root / "preprocessor.json"
    training_path = root / "training.json"
    split_path = root / "split_manifest.csv"
    required = (model_path, preprocessor_path, training_path, split_path)
    if not any(path.exists() for path in required):
        return None
    if not all(path.is_file() for path in required):
        raise RuntimeError(f"incomplete joint checkpoint: {root}")
    training = json.loads(training_path.read_text(encoding="utf-8"))
    if training.get("split_sha256") != split.sha256:
        raise RuntimeError(f"joint checkpoint split mismatch: {training_path}")
    if training.get("feature_columns") != list(feature_columns):
        raise RuntimeError(f"joint checkpoint feature mismatch: {training_path}")
    if int(training.get("candidate_count", 0)) < 1:
        raise RuntimeError(f"joint checkpoint candidate count is invalid: {training_path}")
    if submitted_reference_parameters is not None:
        if training.get("submitted_reference_parameters") != dict(
            submitted_reference_parameters
        ):
            raise RuntimeError(f"joint checkpoint submitted-reference mismatch: {training_path}")
        if training.get("submitted_reference_candidate_index") != 0:
            raise RuntimeError(f"joint checkpoint reference is not candidate zero: {training_path}")
        if training.get("submitted_reference_included") is not True:
            raise RuntimeError(f"joint checkpoint omitted the submitted reference: {training_path}")

    assignment = split.manifest[["examination_key", "split"]].drop_duplicates()
    study = frame.merge(assignment, on="examination_key", how="left", validate="one_to_one")
    if study["split"].isna().any():
        raise RuntimeError("joint checkpoint rows do not match the prepared split")
    train_validation = study["split"].isin(("train", "validation"))
    train_validation_rows = study.loc[train_validation]
    preprocessor = NumericPreprocessor(feature_columns).fit(
        train_validation_rows,
        split_name="train_validation_refit",
        row_keys=train_validation_rows["examination_key"],
    )
    persisted_preprocessor = json.loads(preprocessor_path.read_text(encoding="utf-8"))
    if preprocessor.state_dict() != persisted_preprocessor:
        raise RuntimeError(f"joint checkpoint preprocessor mismatch: {preprocessor_path}")
    expected_split = split.manifest[["patient_key", "examination_key", "split"]].to_csv(
        index=False, lineterminator="\n"
    )
    if split_path.read_text(encoding="utf-8") != expected_split:
        raise RuntimeError(f"joint checkpoint split manifest mismatch: {split_path}")

    model = _new_joint_model(
        len(feature_columns),
        class_names_by_head,
        dict(training.get("model_parameters", {})),
        backbone_kind=training.get("backbone_kind", "original"),
    )
    model.load_state_dict(load_file(str(model_path), device="cpu"), strict=True)
    resolved_device = device or torch.device("cpu")
    model.to(resolved_device)
    model.eval()
    model_hash = file_sha256(model_path)
    evaluations: dict[str, EvaluationBundle] = {}
    for head, class_names in class_names_by_head.items():
        manifest_path = root / "evaluation" / head / "manifest.json"
        if not manifest_path.is_file():
            raise RuntimeError(f"missing joint evaluation checkpoint: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("task") != head
            or manifest.get("class_names") != list(class_names)
            or manifest.get("split_sha256") != split.sha256
            or manifest.get("model_sha256") != model_hash
        ):
            raise RuntimeError(f"invalid joint evaluation checkpoint: {manifest_path}")
        artifact_hashes = dict(manifest.get("artifacts", {}))
        if not artifact_hashes:
            raise RuntimeError(f"missing joint artifact hashes: {manifest_path}")
        for name, expected_hash in artifact_hashes.items():
            artifact = manifest_path.parent / name
            if not artifact.is_file() or file_sha256(artifact) != expected_hash:
                raise RuntimeError(f"joint artifact hash mismatch: {artifact}")
        evaluations[head] = EvaluationBundle(
            manifest_path.parent, manifest_path, artifact_hashes
        )
    return JointStudyRun(
        model=model,
        preprocessor=preprocessor,
        model_path=model_path,
        preprocessor_path=preprocessor_path,
        training_path=training_path,
        evaluations=evaluations,
        selected_parameters=dict(training.get("selected_parameters", {})),
        candidate_count=int(training["candidate_count"]),
        refit_rows=int(training["refit_rows"]),
    )


def _encoded_targets(
    frame: pd.DataFrame,
    class_names_by_head: Mapping[str, Sequence[str]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    targets: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    for head, class_names in class_names_by_head.items():
        if head not in frame.columns:
            raise ValueError(f"study frame is missing label head: {head}")
        if len(class_names) < 2 or len(set(class_names)) != len(class_names):
            raise ValueError(f"{head}: class names must be unique and contain at least two values")
        series = frame[head].astype("string")
        observed = series.notna().to_numpy(dtype=bool)
        unknown = set(series.loc[observed].astype(str)) - set(class_names)
        if unknown:
            raise ValueError(f"{head}: labels outside the declared ontology: {sorted(unknown)}")
        lookup = {name: index for index, name in enumerate(class_names)}
        encoded = series.map(lookup).fillna(-1).to_numpy(dtype=int)
        targets[head] = encoded
        masks[head] = observed
    return targets, masks


_ARCHITECTURE_KEYS = {
    "d_model",
    "n_heads",
    "num_layers",
    "dim_feedforward",
    "dropout",
    "use_attention",
    "retain_ffn",
    "head_dropout",
}


def _candidate_parts(
    candidate: Mapping[str, object],
    *,
    base_model_parameters: Mapping[str, object],
    base_learning_rate: float,
    base_weight_decay: float,
) -> tuple[dict[str, object], float, float]:
    allowed = {*_ARCHITECTURE_KEYS, "learning_rate", "weight_decay"}
    if unknown := set(candidate) - allowed:
        raise ValueError(f"unknown joint-model candidate parameters: {sorted(unknown)}")
    architecture = dict(base_model_parameters)
    architecture.update({key: candidate[key] for key in _ARCHITECTURE_KEYS if key in candidate})
    return (
        architecture,
        float(candidate.get("learning_rate", base_learning_rate)),
        float(candidate.get("weight_decay", base_weight_decay)),
    )


def _new_joint_model(
    feature_count: int,
    class_names_by_head: Mapping[str, Sequence[str]],
    parameters: Mapping[str, object],
    *,
    backbone_kind: str = "original",
) -> JointMTLClassifier:
    architecture = dict(parameters)
    head_dropout = float(architecture.pop("head_dropout", architecture.get("dropout", 0.1)))
    if unknown := set(architecture) - (_ARCHITECTURE_KEYS - {"head_dropout"}):
        raise ValueError(f"unknown joint-model parameters: {sorted(unknown)}")
    backbone_class = {"original": OriginalNumericTabTransformerBackbone,
                      "ft": FTTransformerBackbone}[backbone_kind]
    backbone = backbone_class(feature_count, **architecture)
    return JointMTLClassifier(
        backbone,
        {head: len(classes) for head, classes in class_names_by_head.items()},
        dropout=head_dropout,
    )


def _validation_macro_f1(
    model: JointMTLClassifier,
    dataset: MultiTaskTensorDataset,
    *,
    class_names_by_head: Mapping[str, Sequence[str]],
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    model.to(device)
    model.eval()
    with torch.inference_mode():
        logits = model(dataset.values.to(device), dataset.observed_mask.to(device))
    scores: dict[str, float] = {}
    for head in class_names_by_head:
        observed = dataset.label_masks[head].cpu().numpy().astype(bool)
        predictions = logits[head].argmax(dim=1).cpu().numpy()[observed]
        truth = dataset.targets[head].cpu().numpy()[observed]
        scores[head] = float(f1_score(truth, predictions, average="macro", zero_division=0))
    return float(np.mean(list(scores.values()))), scores


def run_joint_multitask_study(
    output_root: str | Path,
    *,
    frame: pd.DataFrame,
    split: PatientSplitResult,
    feature_columns: Sequence[str],
    class_names_by_head: Mapping[str, Sequence[str]],
    provenance_by_head: Mapping[str, LabelProvenance],
    random_state: int,
    model_parameters: Mapping[str, object] | None = None,
    parameter_candidates: Sequence[Mapping[str, object]] | None = None,
    submitted_reference_parameters: Mapping[str, object] | None = None,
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
    model_name: str = "joint_original_numeric_tabtransformer",
    backbone_kind: str = "original",
    report_candidate_progress: bool = False,
) -> JointStudyRun:

    device = device or torch.device("cpu")
    heads = set(class_names_by_head)
    if not heads or set(provenance_by_head) != heads:
        raise ValueError("provenance_by_head must exactly match all output heads")
    for provenance in provenance_by_head.values():
        provenance.validate()
    configured_head_weights = dict(head_weights or {})
    configured_class_weights = dict(class_weights or {})
    if unknown := set(configured_head_weights) - heads:
        raise ValueError(f"head weights contain unknown heads: {sorted(unknown)}")
    if unknown := set(configured_class_weights) - heads:
        raise ValueError(f"class weights contain unknown heads: {sorted(unknown)}")
    class_weight_tensors: dict[str, torch.Tensor] = {}
    for head, values in configured_class_weights.items():
        weights = torch.as_tensor(values, dtype=torch.float32)
        if weights.ndim != 1 or len(weights) != len(class_names_by_head[head]):
            raise ValueError(f"{head}: class weights do not match declared classes")
        if not bool(torch.isfinite(weights).all()) or not bool((weights > 0).all()):
            raise ValueError(f"{head}: class weights must be finite and positive")
        class_weight_tensors[head] = weights
    required = {"patient_key", "examination_key", *feature_columns, *heads}
    if missing := required - set(frame.columns):
        raise ValueError(f"study frame is missing columns: {sorted(missing)}")
    root = Path(output_root)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("joint-study output directory must be new or empty")

    assignment = split.manifest[["examination_key", "split"]].drop_duplicates()
    study = frame.merge(assignment, on="examination_key", how="left", validate="one_to_one")
    if study["split"].isna().any():
        raise ValueError("some examinations are absent from the split manifest")
    targets, label_masks = _encoded_targets(study, class_names_by_head)
    any_label = np.column_stack(list(label_masks.values())).any(axis=1)
    if not bool(any_label.all()):
        raise ValueError(
            f"{int((~any_label).sum())} rows contain no observed label for any output head"
        )
    row_masks = {
        name: study["split"].eq(name).to_numpy() for name in ("train", "validation", "test")
    }
    for head in sorted(heads):
        absent = [
            split_name
            for split_name, row_mask in row_masks.items()
            if not bool((row_mask & label_masks[head]).any())
        ]
        if absent:
            raise ValueError(f"{head}: no observed labels in splits {absent}")

    train_rows = study.loc[row_masks["train"]]
    selection_preprocessor = NumericPreprocessor(feature_columns).fit(
        train_rows,
        split_name="train",
        row_keys=train_rows["examination_key"],
    )
    selection_transformed = {
        name: selection_preprocessor.transform(study.loc[row_mask])
        for name, row_mask in row_masks.items()
    }
    selection_datasets = {
        name: MultiTaskTensorDataset(
            selection_transformed[name],
            {head: values[row_mask] for head, values in targets.items()},
            {head: values[row_mask] for head, values in label_masks.items()},
        )
        for name, row_mask in row_masks.items()
    }
    candidates = list(parameter_candidates or [dict(model_parameters or {})])
    if not candidates:
        raise ValueError("at least one joint-model parameter candidate is required")
    submitted_reference = (
        dict(submitted_reference_parameters)
        if submitted_reference_parameters is not None
        else None
    )
    if submitted_reference is not None and dict(candidates[0]) != submitted_reference:
        raise ValueError(
            "the exact submitted reference must be candidate zero in the joint search"
        )
    candidate_records: list[dict[str, object]] = []
    selected: tuple[float, float, int, dict[str, object], int] | None = None
    for index, candidate in enumerate(candidates):
        if report_candidate_progress:
            print(f"source selection candidate {index + 1}/{len(candidates)} started", flush=True)
        architecture, candidate_lr, candidate_wd = _candidate_parts(
            candidate,
            base_model_parameters=dict(model_parameters or {}),
            base_learning_rate=learning_rate,
            base_weight_decay=weight_decay,
        )
        seed_everything(random_state + index)
        generator = torch.Generator().manual_seed(random_state + index)
        train_batches = DataLoader(
            selection_datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
        )
        validation_batches = DataLoader(
            selection_datasets["validation"], batch_size=batch_size, shuffle=False
        )
        candidate_model = _new_joint_model(
            len(feature_columns), class_names_by_head, architecture, backbone_kind=backbone_kind
        )
        optimizer = torch.optim.AdamW(
            candidate_model.parameters(), lr=candidate_lr, weight_decay=candidate_wd
        )
        fit = fit_joint_model(
            candidate_model,
            train_batches,
            validation_batches,
            optimizer=optimizer,
            device=device,
            max_epochs=max_epochs,
            patience=patience,
            loss_name=loss_name,
            focal_gamma=focal_gamma,
            head_weights=configured_head_weights,
            class_weights=class_weight_tensors,
        )
        mean_macro_f1, per_head_macro_f1 = _validation_macro_f1(
            candidate_model,
            selection_datasets["validation"],
            class_names_by_head=class_names_by_head,
            device=device,
        )
        if report_candidate_progress:
            print(
                f"source selection candidate {index + 1}/{len(candidates)} completed "
                f"validation_macro_f1={mean_macro_f1:.8f}, best_epoch={fit.best_epoch}",
                flush=True,
            )
        resolved_parameters = {
            **architecture,
            "learning_rate": candidate_lr,
            "weight_decay": candidate_wd,
        }
        candidate_records.append(
            {
                "candidate_index": index,
                "is_submitted_reference": (
                    submitted_reference is not None and index == 0
                ),
                "parameters": resolved_parameters,
                "validation_mean_macro_f1": mean_macro_f1,
                "validation_macro_f1_by_head": per_head_macro_f1,
                "best_epoch": fit.best_epoch,
                "best_validation_loss": fit.best_validation_loss,
                "history": list(fit.history),
            }
        )
        selection_key = (mean_macro_f1, -fit.best_validation_loss, -index)
        if selected is None or selection_key > (selected[0], -selected[1], -selected[2]):
            selected = (
                mean_macro_f1,
                fit.best_validation_loss,
                index,
                resolved_parameters,
                fit.best_epoch,
            )
    assert selected is not None
    _, _, selected_index, selected_parameters, selected_epoch = selected
    for record in candidate_records:
        record["is_selected"] = record["candidate_index"] == selected_index
    final_architecture, final_learning_rate, final_weight_decay = _candidate_parts(
        selected_parameters,
        base_model_parameters={},
        base_learning_rate=learning_rate,
        base_weight_decay=weight_decay,
    )

    train_validation_mask = row_masks["train"] | row_masks["validation"]
    train_validation_rows = study.loc[train_validation_mask]
    preprocessor = NumericPreprocessor(feature_columns).fit(
        train_validation_rows,
        split_name="train_validation_refit",
        row_keys=train_validation_rows["examination_key"],
    )
    transformed = {
        name: preprocessor.transform(study.loc[row_mask]) for name, row_mask in row_masks.items()
    }
    refit_features = preprocessor.transform(train_validation_rows)
    refit_dataset = MultiTaskTensorDataset(
        refit_features,
        {head: values[train_validation_mask] for head, values in targets.items()},
        {head: values[train_validation_mask] for head, values in label_masks.items()},
    )
    refit_generator = torch.Generator().manual_seed(random_state)
    refit_batches = DataLoader(
        refit_dataset, batch_size=batch_size, shuffle=True, generator=refit_generator
    )
    seed_everything(random_state)
    model = _new_joint_model(
        len(feature_columns), class_names_by_head, final_architecture, backbone_kind=backbone_kind
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=final_learning_rate, weight_decay=final_weight_decay
    )
    refit_history = fit_joint_model_fixed_epochs(
        model,
        refit_batches,
        optimizer=optimizer,
        device=device,
        epochs=selected_epoch,
        loss_name=loss_name,
        focal_gamma=focal_gamma,
        head_weights=configured_head_weights,
        class_weights=class_weight_tensors,
    )

    root.mkdir(parents=True, exist_ok=True)
    selection_rows: list[dict[str, object]] = []
    for record in candidate_records:
        row: dict[str, object] = {
            "candidate_index": record["candidate_index"],
            "is_submitted_reference": record["is_submitted_reference"],
            "is_selected": record["is_selected"],
            "validation_mean_macro_f1": record["validation_mean_macro_f1"],
            "best_epoch": record["best_epoch"],
            "best_validation_loss": record["best_validation_loss"],
        }
        row.update(
            {f"parameter__{name}": value for name, value in record["parameters"].items()}
        )
        row.update(
            {
                f"validation_macro_f1__{head}": value
                for head, value in record["validation_macro_f1_by_head"].items()
            }
        )
        selection_rows.append(row)
    pd.DataFrame(selection_rows).sort_values("candidate_index").to_csv(
        root / "hyperparameter_selection.csv", index=False, lineterminator="\n"
    )
    model_path = root / "model.safetensors"
    save_file(
        {name: value.detach().cpu().contiguous() for name, value in model.state_dict().items()},
        str(model_path),
    )
    preprocessor_path = root / "preprocessor.json"
    preprocessor_path.write_text(
        json.dumps(preprocessor.state_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    training_path = root / "training.json"
    training_path.write_text(
        json.dumps(
            {
                "selection_split": "validation",
                "selection_metric": "mean_macro_f1_across_output_heads",
                "test_used_for_selection": False,
                "candidate_count": len(candidate_records),
                "candidates": candidate_records,
                "submitted_reference_parameters": submitted_reference,
                "submitted_reference_candidate_index": (
                    0 if submitted_reference is not None else None
                ),
                "submitted_reference_included": submitted_reference is not None,
                "selected_candidate_index": selected_index,
                "selected_is_submitted_reference": (
                    submitted_reference is not None and selected_index == 0
                ),
                "selected_parameters": selected_parameters,
                "selected_refit_epochs": selected_epoch,
                "refit_scope": "train_plus_validation_after_model_selection",
                "refit_rows": len(train_validation_rows),
                "refit_history": list(refit_history),
                "preprocessor_fit_scope": "train_plus_validation_after_model_selection",
                "feature_columns": list(feature_columns),
                "split_sha256": split.sha256,
                "random_state": random_state,
                "model_class": "JointMTLClassifier",
                "backbone_kind": backbone_kind,
                "backbone_class": type(model.backbone).__name__,
                "submitted_architecture_contract": {
                    "tokenization": "independent_linear_1_to_d_model_per_scalar_feature",
                    "pooling": "cls_token" if backbone_kind == "ft" else "masked_mean_pooling",
                    "head": "layernorm_linear_relu_dropout_linear",
                    "cls_token": backbone_kind == "ft",
                    "additional_feature_embedding": False,
                },
                "model_parameters": final_architecture,
                "learning_rate": final_learning_rate,
                "weight_decay": final_weight_decay,
                "loss_name": loss_name,
                "focal_gamma": focal_gamma,
                "head_weights": configured_head_weights,
                "class_weights": configured_class_weights,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "split_manifest.csv").write_text(
        split.manifest[["patient_key", "examination_key", "split"]].to_csv(
            index=False, lineterminator="\n"
        ),
        encoding="utf-8",
    )

    test_dataset = MultiTaskTensorDataset(
        transformed["test"],
        {head: values[row_masks["test"]] for head, values in targets.items()},
        {head: values[row_masks["test"]] for head, values in label_masks.items()},
    )
    model.to(device)
    model.eval()
    with torch.inference_mode():
        logits = model(
            test_dataset.values.to(device),
            test_dataset.observed_mask.to(device),
        )
    test_rows = study.loc[row_masks["test"]].reset_index(drop=True)
    evaluations: dict[str, EvaluationBundle] = {}
    model_sha256 = file_sha256(model_path)
    for head, class_names in class_names_by_head.items():
        observed = label_masks[head][row_masks["test"]]
        probabilities = torch.softmax(logits[head], dim=1).cpu().numpy()[observed]
        predictions = probabilities.argmax(axis=1)
        labelled_rows = test_rows.loc[observed]
        evaluations[head] = write_evaluation_bundle(
            root / "evaluation" / head,
            run_id=f"joint-{head}-{random_state}",
            task=head,
            model_name=model_name,
            split_sha256=split.sha256,
            model_sha256=model_sha256,
            patient_keys=labelled_rows["patient_key"].astype(str).tolist(),
            examination_keys=labelled_rows["examination_key"].astype(str).tolist(),
            y_true=targets[head][row_masks["test"]][observed],
            y_pred=predictions,
            y_probability=probabilities,
            class_names=class_names,
            bootstrap_replicates=bootstrap_replicates,
        )
    return JointStudyRun(
        model=model,
        preprocessor=preprocessor,
        model_path=model_path,
        preprocessor_path=preprocessor_path,
        training_path=training_path,
        evaluations=evaluations,
        selected_parameters=selected_parameters,
        candidate_count=len(candidate_records),
        refit_rows=len(train_validation_rows),
    )
