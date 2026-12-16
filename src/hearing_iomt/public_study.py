import argparse
import csv
import json
from pathlib import Path

import torch

from hearing_iomt.data.public_sources import (
    CLASSES_BY_HEAD, FEATURE_COLUMNS, FEATURE_GROUPS, PROVENANCE_BY_HEAD,
    SOURCE_SHA256, load_public_study,
)
from hearing_iomt.data.splits import patient_level_split
from hearing_iomt.evaluation.ablation import build_reviewer_ablation_plan
from hearing_iomt.study.ablation_runner import run_joint_ablation_suite
from hearing_iomt.study.joint_runner import run_joint_multitask_study
from hearing_iomt.study.sensitivity import one_factor_sensitivity_grid, run_joint_sensitivity_suite
from hearing_iomt.training.search_space import (
    sample_parameter_candidates, sample_parameter_candidates_with_reference,
)

SEED = 20260910
SEARCH_SPACE = {
    "d_model": [64, 128, 256],
    "n_heads": [4, 8],
    "num_layers": [2, 4, 6],
    "dim_feedforward": [128, 256, 512],
    "dropout": [0.0, 0.1, 0.2],
    "head_dropout": [0.1],
    "learning_rate": {"type": "log_float", "low": 1e-5, "high": 1e-3},
    "weight_decay": {"type": "log_float", "low": 1e-6, "high": 1e-2},
}
REFERENCE = {
    "d_model": 128, "n_heads": 8, "num_layers": 6, "dim_feedforward": 256,
    "dropout": 0.1, "head_dropout": 0.1, "learning_rate": 3e-4, "weight_decay": 1e-4,
}
QUICK_SPACE = {"d_model": [8, 16], "n_heads": [2], "num_layers": [1], "dim_feedforward": [16]}

OFAT_AXES = {
    "d_model": [64, 128, 256],
    "n_heads": [4, 8],
    "num_layers": [2, 4, 6],
    "dim_feedforward": [128, 256, 512],
    "dropout": [0.0, 0.1, 0.2, 0.3],
    "learning_rate": [1e-4, 3e-4, 1e-3],
    "weight_decay": [1e-6, 1e-4, 1e-2],
}
QUICK_OFAT_AXES = {
    **OFAT_AXES,
    "d_model": [8, 16, 32],
    "n_heads": [2, 4],
    "num_layers": [1, 2, 3],
    "dim_feedforward": [16, 32, 64],
}


def sensitivity_grid(training, quick):
    reference = {
        "dropout": 0.1,
        "head_dropout": 0.1,
        **training["model_parameters"],
        "learning_rate": training["learning_rate"],
        "weight_decay": training["weight_decay"],
    }
    return one_factor_sensitivity_grid(reference, QUICK_OFAT_AXES if quick else OFAT_AXES)


def summarize_ofat(path, grid, split_hash):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    runs = manifest["runs"]
    if [row["name"] for row in runs] != list(grid):
        raise RuntimeError("incomplete sensitivity grid")
    reference = grid["reference"]
    rows = []
    for run in runs:
        name = run["name"]
        params = run["parameters"]
        changed = [key for key in reference if params[key] != reference[key]]
        if params != grid[name] or len(changed) != int(name != "reference"):
            raise RuntimeError(f"{name}: invalid parameter change")
        scores = {}
        for relative in run["evaluation_manifests"]:
            evaluation = path.parent / relative
            head = evaluation.parent.name
            meta = json.loads(evaluation.read_text(encoding="utf-8"))
            if meta["split_sha256"] != split_hash or head in scores:
                raise RuntimeError(f"{name}: invalid evaluation for {head}")
            with evaluation.with_name("overall_metrics.csv").open(encoding="utf-8-sig") as stream:
                scores[head] = float(next(csv.DictReader(stream))["macro_f1"])
        if set(scores) != set(CLASSES_BY_HEAD) or not all(0 <= x <= 1 for x in scores.values()):
            raise RuntimeError(f"{name}: expected eight valid Macro-F1 scores")
        factor = changed[0] if changed else ""
        rows.append({
            "condition": name,
            "factor": factor,
            "reference_value": reference.get(factor, ""),
            "value": params.get(factor, ""),
            **scores,
            "mean_macro_f1": sum(scores.values()) / len(scores),
        })
    with path.with_name("summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def training_class_weights(frame, split):
    study = frame.merge(
        split.manifest[["examination_key", "split"]],
        on="examination_key", how="left", validate="one_to_one",
    )
    train = study.loc[study["split"].eq("train")]
    weights = {}
    for head, classes in CLASSES_BY_HEAD.items():
        observed = train[head].dropna().astype(str)
        counts = observed.value_counts()
        if set(counts.index) != set(classes):
            raise ValueError(f"{head}: training labels do not cover the expected classes")
        weights[head] = [
            len(observed) / (len(classes) * int(counts[name])) for name in classes
        ]
    return weights


def run_attention_study(root, training, common):
    """Compare matched post-norm encoders with and without self-attention."""
    rows = []
    base_seed = common["random_state"]
    for seed in range(base_seed, base_seed + 3):
        for mode in ("all", "no_tymp"):
            columns = [
                col for group in sorted(FEATURE_GROUPS)
                if mode == "all" or group != "tympanometry"
                for col in FEATURE_GROUPS[group]
            ]
            for arm in ("full", "without_self_attention"):
                enabled = arm == "full"
                print(f"Attention study: {seed} {mode} {arm}", flush=True)
                run = run_joint_multitask_study(
                    root / str(seed) / mode / arm,
                    **{**common, "random_state": seed},
                    feature_columns=columns,
                    model_parameters={
                        **training["model_parameters"],
                        "use_attention": enabled, "retain_ffn": not enabled,
                    },
                    learning_rate=training["learning_rate"],
                    weight_decay=training["weight_decay"],
                    model_name=f"joint_{mode}_{arm}",
                )
                scores = {}
                for head, bundle in run.evaluations.items():
                    path = bundle.manifest_path
                    meta = json.loads(path.read_text(encoding="utf-8"))
                    if meta["split_sha256"] != common["split"].sha256:
                        raise RuntimeError(f"Split mismatch for {head}")
                    with path.with_name("overall_metrics.csv").open(encoding="utf-8-sig") as stream:
                        scores[head] = float(next(csv.DictReader(stream))["macro_f1"])
                if scores.keys() != CLASSES_BY_HEAD.keys() or not all(0 <= x <= 1 for x in scores.values()):
                    raise RuntimeError("Expected eight valid Macro-F1 scores")
                rows.append({
                    "seed": seed, "features": mode, "arm": arm, **scores,
                    "mean_macro_f1": sum(scores.values()) / len(scores),
                })
    with (root / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the joint audiology model on the two public sources.")
    parser.add_argument("--nhanes", type=Path, required=True, help="CDC P_AUX.xpt")
    parser.add_argument("--ohhr", type=Path, required=True, help="Zenodo v1.0.0.0 data.zip")
    parser.add_argument("--output", type=Path, required=True, help="new directory for local results")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--quick", action="store_true", help="two candidates, one epoch and ten bootstrap draws")
    parser.add_argument("--ablation", action="store_true", help="run the fixed-split 15-condition ablation suite")
    parser.add_argument("--ofat", action="store_true", help="run one-factor-at-a-time sensitivity analysis after selection")
    parser.add_argument("--attention-study", action="store_true",
                        help="compare full and attention-disabled encoders across three seeds and two feature sets")
    args = parser.parse_args()
    if args.attention_study and not 0 <= args.seed <= 2**32 - 30:
        parser.error("choose a seed between 0 and 4294967266 for the search and paired runs")
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.output.exists():
        parser.error("--output must be a new directory")
    torch.set_num_threads(args.threads)
    print("Reading the two pinned public inputs", flush=True)
    frame = load_public_study(args.nhanes, args.ohhr)
    sources = frame.groupby("source_dataset")["patient_key"].nunique().to_dict()
    print(f"Prepared {len(frame)} examinations: {sources}", flush=True)
    if set(sources) != set(SOURCE_SHA256) or len(FEATURE_COLUMNS) != 34 or len(CLASSES_BY_HEAD) != 8:
        raise RuntimeError("unexpected data sources or study schema")

    split = patient_level_split(
        frame, stratify_columns=CLASSES_BY_HEAD, random_state=args.seed,
        candidate_count=16 if args.quick else 512,
    )
    if not split.audit["overlap_count"].eq(0).all():
        raise RuntimeError("patient overlap across partitions")
    if args.quick:
        candidates = sample_parameter_candidates(
            QUICK_SPACE, budget=2, random_state=args.seed, model_name="public-numeric-transformer",
        )
    else:
        candidates = sample_parameter_candidates_with_reference(
            SEARCH_SPACE, reference=REFERENCE, budget=30, random_state=args.seed,
            model_name="original_numeric_tabtransformer",
        )
    common = {
        "class_weights": training_class_weights(frame, split),
        "head_weights": {head: 1.0 for head in CLASSES_BY_HEAD},
        "frame": frame, "split": split, "class_names_by_head": CLASSES_BY_HEAD,
        "provenance_by_head": PROVENANCE_BY_HEAD, "random_state": args.seed,
        "max_epochs": 1 if args.quick else 100, "patience": 1 if args.quick else 10,
        "batch_size": 128 if args.quick else 64, "bootstrap_replicates": 10 if args.quick else 1000,
        "device": torch.device(args.device),
    }
    args.output.mkdir(parents=True)
    result = run_joint_multitask_study(
        args.output / "joint", **common, feature_columns=FEATURE_COLUMNS,
        submitted_reference_parameters=None if args.quick else REFERENCE,
        parameter_candidates=candidates, report_candidate_progress=True,
    )
    manifest_by_head = {
        head: json.loads(bundle.manifest_path.read_text(encoding="utf-8"))
        for head, bundle in result.evaluations.items()
    }
    if set(manifest_by_head) != set(CLASSES_BY_HEAD) or any(
        item["patient_count"] < 1 or item["bootstrap_replicates"] != common["bootstrap_replicates"]
        for item in manifest_by_head.values()
    ):
        raise RuntimeError("evaluation must cover all eight heads")
    training = json.loads(result.training_path.read_text(encoding="utf-8"))
    plan = build_reviewer_ablation_plan(FEATURE_GROUPS, split_sha256=split.sha256)
    if args.ablation:
        run_joint_ablation_suite(
            args.output / "ablation", **common, plan=plan, feature_groups=FEATURE_GROUPS,
            model_parameters=training["model_parameters"], learning_rate=training["learning_rate"],
            weight_decay=training["weight_decay"],
        )
    ofat_count = 0
    if args.ofat:
        grid = sensitivity_grid(training, args.quick)
        path = run_joint_sensitivity_suite(
            args.output / "sensitivity", **common, feature_columns=FEATURE_COLUMNS, parameter_grid=grid,
        )
        summarize_ofat(path, grid, split.sha256)
        ofat_count = len(grid)
    receipt = {
        "mode": "quick" if args.quick else "full", "source_sha256": SOURCE_SHA256,
        "source_patients": sources, "examinations": len(frame), "features": len(FEATURE_COLUMNS),
        "label_counts_by_source": frame.groupby("source_dataset")[list(CLASSES_BY_HEAD)].count().to_dict("index"),
        "test_patients_by_head": {head: item["patient_count"] for head, item in manifest_by_head.items()},
        "candidates": result.candidate_count, "test_used_for_selection": training["test_used_for_selection"],
        "bootstrap_replicates": common["bootstrap_replicates"],
        "patient_overlap_count": int(split.audit["overlap_count"].sum()),
        "ablation_conditions_planned": len(plan.specs), "ablation_executed": args.ablation,
    }
    if args.attention_study:
        run_attention_study(args.output / "attention", training, common)
        receipt["attention_summary"] = "attention/summary.csv"
        receipt["attention_seeds"] = list(range(args.seed, args.seed + 3))
    if args.ofat:
        receipt["ofat_conditions"] = ofat_count
        receipt["ofat_summary"] = "sensitivity/summary.csv"
    (args.output / "run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
