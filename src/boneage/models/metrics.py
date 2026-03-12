"""Custom metrics for bone age evaluation."""

from __future__ import annotations

import torch
from torchmetrics import Metric

from boneage.data.preprocessing import AGE_MEAN, AGE_STD


class MAEMonths(Metric):
    """Mean Absolute Error in months (rescaled from z-scores)."""

    full_state_update: bool = False

    def __init__(self):
        super().__init__()
        self.add_state("sum_ae", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, targets_months: torch.Tensor) -> None:
        """Update with z-scored predictions and targets in months.

        Args:
            preds: Predicted z-scores (B,).
            targets_months: True bone age in months (B,).
        """
        preds_months = preds * AGE_STD + AGE_MEAN
        self.sum_ae += torch.abs(preds_months - targets_months).sum()
        self.count += targets_months.numel()

    def compute(self) -> torch.Tensor:
        return self.sum_ae / self.count


class RMSEMonths(Metric):
    """Root Mean Squared Error in months."""

    full_state_update: bool = False

    def __init__(self):
        super().__init__()
        self.add_state("sum_se", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, targets_months: torch.Tensor) -> None:
        preds_months = preds * AGE_STD + AGE_MEAN
        self.sum_se += ((preds_months - targets_months) ** 2).sum()
        self.count += targets_months.numel()

    def compute(self) -> torch.Tensor:
        return torch.sqrt(self.sum_se / self.count)
