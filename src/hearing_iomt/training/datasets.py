from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch
from torch.utils.data import Dataset

from hearing_iomt.data.preprocessing import TransformedFeatures


class MultiTaskTensorDataset(Dataset):
    def __init__(
        self,
        features: TransformedFeatures,
        targets: Mapping[str, np.ndarray],
        label_masks: Mapping[str, np.ndarray],
    ) -> None:
        self.values = torch.as_tensor(features.values, dtype=torch.float32)
        self.observed_mask = torch.as_tensor(features.observed_mask, dtype=torch.bool)
        if set(targets) != set(label_masks) or not targets:
            raise ValueError("targets and label_masks must contain identical heads")
        self.targets = {
            name: torch.as_tensor(value, dtype=torch.long) for name, value in targets.items()
        }
        self.label_masks = {
            name: torch.as_tensor(value, dtype=torch.bool) for name, value in label_masks.items()
        }
        lengths = {
            len(self.values),
            len(self.observed_mask),
            *(len(value) for value in self.targets.values()),
            *(len(value) for value in self.label_masks.values()),
        }
        if len(lengths) != 1:
            raise ValueError("features, targets, and masks must be row-aligned")

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int) -> dict[str, object]:
        return {
            "values": self.values[index],
            "observed_mask": self.observed_mask[index],
            "targets": {name: value[index] for name, value in self.targets.items()},
            "label_masks": {name: value[index] for name, value in self.label_masks.items()},
        }
