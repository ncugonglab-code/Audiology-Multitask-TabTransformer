from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn.functional as functional


def _focal_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    gamma: float,
    class_weight: torch.Tensor | None,
) -> torch.Tensor:
    if gamma < 0:
        raise ValueError("focal gamma must be non-negative")
    log_probability = functional.log_softmax(logits, dim=1)
    log_pt = log_probability.gather(1, targets.unsqueeze(1)).squeeze(1)
    pt = log_pt.exp()
    losses = ((1.0 - pt) ** gamma) * (-log_pt)
    if class_weight is None:
        return losses.mean()
    alpha = class_weight.gather(0, targets)
    denominator = alpha.sum().clamp_min(torch.finfo(losses.dtype).eps)
    return (losses * alpha).sum() / denominator


def masked_multitask_loss(
    logits: Mapping[str, torch.Tensor],
    targets: Mapping[str, torch.Tensor],
    masks: Mapping[str, torch.Tensor],
    *,
    head_weights: Mapping[str, float] | None = None,
    class_weights: Mapping[str, torch.Tensor] | None = None,
    loss_name: str = "cross_entropy",
    focal_gamma: float = 2.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:

    if set(logits) != set(targets) or set(logits) != set(masks):
        raise ValueError("logits, targets, and masks must contain the same heads")
    head_weights = dict(head_weights or {})
    class_weights = dict(class_weights or {})
    weighted_losses: list[torch.Tensor] = []
    contributing_weights: list[float] = []
    per_head: dict[str, torch.Tensor] = {}

    for name in sorted(logits):
        mask = masks[name].to(device=logits[name].device, dtype=torch.bool)
        if mask.ndim != 1 or len(mask) != logits[name].shape[0]:
            raise ValueError(f"{name}: mask must be one-dimensional and batch-aligned")
        if not bool(mask.any()):
            continue
        selected_logits = logits[name][mask]
        selected_targets = targets[name].to(logits[name].device)[mask]
        class_weight = class_weights.get(name)
        if class_weight is not None:
            class_weight = class_weight.to(logits[name].device)
        if loss_name == "cross_entropy":
            loss = functional.cross_entropy(selected_logits, selected_targets, weight=class_weight)
        elif loss_name == "focal":
            loss = _focal_cross_entropy(
                selected_logits,
                selected_targets,
                gamma=focal_gamma,
                class_weight=class_weight,
            )
        else:
            raise ValueError(f"Unsupported loss {loss_name!r}")
        weight = float(head_weights.get(name, 1.0))
        if weight <= 0:
            raise ValueError(f"{name}: head weight must be positive")
        per_head[name] = loss
        weighted_losses.append(loss * weight)
        contributing_weights.append(weight)

    if not weighted_losses:
        raise ValueError("Batch contains no observed labels for any requested head")
    total = torch.stack(weighted_losses).sum() / sum(contributing_weights)
    return total, per_head
