from __future__ import annotations

import copy
import random
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .losses import masked_multitask_loss


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass(frozen=True)
class FitResult:
    best_epoch: int
    best_validation_loss: float
    history: tuple[dict[str, float], ...]
    model_state_dict: dict[str, torch.Tensor]


def _move_mapping(
    values: Mapping[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    return {name: value.to(device) for name, value in values.items()}


def _epoch(
    model: nn.Module,
    batches: Iterable[Mapping[str, object]],
    *,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    loss_name: str,
    focal_gamma: float,
    head_weights: Mapping[str, float] | None,
    class_weights: Mapping[str, torch.Tensor] | None,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    batch_count = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in batches:
            values = batch["values"]
            observed_mask = batch["observed_mask"]
            targets = batch["targets"]
            label_masks = batch["label_masks"]
            if not isinstance(values, torch.Tensor) or not isinstance(observed_mask, torch.Tensor):
                raise TypeError("values and observed_mask must be tensors")
            if not isinstance(targets, Mapping) or not isinstance(label_masks, Mapping):
                raise TypeError("targets and label_masks must be mappings")
            values = values.to(device)
            observed_mask = observed_mask.to(device)
            targets_device = _move_mapping(targets, device)
            masks_device = _move_mapping(label_masks, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(values, observed_mask)
            loss, _ = masked_multitask_loss(
                logits,
                targets_device,
                masks_device,
                head_weights=head_weights,
                class_weights=class_weights,
                loss_name=loss_name,
                focal_gamma=focal_gamma,
            )
            if training:
                loss.backward()
                optimizer.step()
            total_loss += float(loss.detach().cpu())
            batch_count += 1
    if batch_count == 0:
        raise ValueError("Data loader yielded no batches")
    return total_loss / batch_count


def fit_joint_model(
    model: nn.Module,
    train_batches: Iterable[Mapping[str, object]],
    validation_batches: Iterable[Mapping[str, object]],
    *,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_epochs: int,
    patience: int,
    loss_name: str = "cross_entropy",
    focal_gamma: float = 2.0,
    head_weights: Mapping[str, float] | None = None,
    class_weights: Mapping[str, torch.Tensor] | None = None,
) -> FitResult:
    if max_epochs < 1 or patience < 1:
        raise ValueError("max_epochs and patience must be positive")
    model.to(device)
    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    stale = 0
    for epoch in range(1, max_epochs + 1):
        train_loss = _epoch(
            model,
            train_batches,
            device=device,
            optimizer=optimizer,
            loss_name=loss_name,
            focal_gamma=focal_gamma,
            head_weights=head_weights,
            class_weights=class_weights,
        )
        validation_loss = _epoch(
            model,
            validation_batches,
            device=device,
            optimizer=None,
            loss_name=loss_name,
            focal_gamma=focal_gamma,
            head_weights=head_weights,
            class_weights=class_weights,
        )
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "validation_loss": validation_loss,
            }
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    return FitResult(
        best_epoch=best_epoch,
        best_validation_loss=best_loss,
        history=tuple(history),
        model_state_dict=best_state,
    )


def fit_joint_model_fixed_epochs(
    model: nn.Module,
    train_batches: Iterable[Mapping[str, object]],
    *,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    loss_name: str = "cross_entropy",
    focal_gamma: float = 2.0,
    head_weights: Mapping[str, float] | None = None,
    class_weights: Mapping[str, torch.Tensor] | None = None,
) -> tuple[dict[str, float], ...]:

    if epochs < 1:
        raise ValueError("epochs must be positive")
    model.to(device)
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        train_loss = _epoch(
            model,
            train_batches,
            device=device,
            optimizer=optimizer,
            loss_name=loss_name,
            focal_gamma=focal_gamma,
            head_weights=head_weights,
            class_weights=class_weights,
        )
        history.append({"epoch": float(epoch), "train_loss": train_loss})
    return tuple(history)
