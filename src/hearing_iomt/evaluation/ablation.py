from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .contracts import AblationSpec, validate_ablation_suite


@dataclass(frozen=True)
class AblationPlan:
    specs: tuple[AblationSpec, ...]
    skipped_not_applicable: Mapping[str, str]


def build_reviewer_ablation_plan(
    feature_groups: Mapping[str, Sequence[str]],
    *,
    split_sha256: str,
) -> AblationPlan:

    available = {name for name, columns in feature_groups.items() if columns}
    all_groups = frozenset(available)
    if not all_groups:
        raise ValueError("at least one feature group is required")
    specs: list[AblationSpec] = []
    skipped: dict[str, str] = {}

    def add(name: str, groups: set[str], *, attention: bool = True, joint: bool = True) -> None:
        missing = groups - available
        if missing:
            skipped[name] = "not applicable; missing groups: " + ", ".join(sorted(missing))
            return
        specs.append(
            AblationSpec(
                name=name,
                feature_groups=frozenset(groups),
                attention_enabled=attention,
                joint_mtl=joint,
                split_sha256=split_sha256,
            )
        )

    add("full_model", set(all_groups))
    add("ac_only", {"ac"})
    add("bc_only", {"bc"})
    add("tympanometry_only", {"tympanometry"})
    add("ac_bc", {"ac", "bc"})
    add("ac_bc_abg", {"ac", "bc", "abg"})
    if "abg" in available:
        add("without_abg", set(all_groups - {"abg"}))
    else:
        skipped["without_abg"] = "not applicable; ABG is absent"
    if "tympanometry" in available:
        add("without_tympanometry", set(all_groups - {"tympanometry"}))
    else:
        skipped["without_tympanometry"] = "not applicable; tympanometry is absent"
    ac_information = {"ac", "pta", "abg"}
    if "ac" in available and all_groups - ac_information:
        add("without_ac_information", set(all_groups - ac_information))
        add("without_direct_ac", set(all_groups - {"ac"}))
    else:
        skipped["without_ac_information"] = "not applicable; AC or remaining groups are absent"
        skipped["without_direct_ac"] = "not applicable; AC or remaining groups are absent"
    bc_information = {"bc", "abg"}
    if "bc" in available and all_groups - bc_information:
        add("without_bc_information", set(all_groups - bc_information))
    else:
        skipped["without_bc_information"] = "not applicable; BC or remaining groups are absent"
    if "pta" in available and len(all_groups) > 1:
        add("without_pta", set(all_groups - {"pta"}))
    else:
        skipped["without_pta"] = "not applicable; PTA is absent or the only feature group"
    # The historical condition name denotes a full encoder bypass with all input features.
    add("without_attention", set(all_groups), attention=False)
    add("single_task", set(all_groups), joint=False)
    add("joint_mtl", set(all_groups), joint=True)
    validate_ablation_suite(
        specs,
        allowed_feature_groups=available,
        required_names=[spec.name for spec in specs],
    )
    return AblationPlan(tuple(specs), skipped)
