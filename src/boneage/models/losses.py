"""Loss functions for bone age multi-task learning."""

from __future__ import annotations

import torch
import torch.nn as nn


class MultiTaskLoss(nn.Module):
    """Multi-task loss with learnable uncertainty weighting.

    Implements "Multi-Task Learning Using Uncertainty to Weigh Losses"
    (Kendall et al., 2018). Each task has a learnable log-variance parameter
    that automatically balances the loss contributions.
    """

    def __init__(self, tasks: list[str] = ("age", "sex")):
        super().__init__()
        self.tasks = list(tasks)
        # Learnable log-variance for each task (initialized to 0 = equal weight)
        self.log_vars = nn.ParameterDict({
            task: nn.Parameter(torch.zeros(1)) for task in self.tasks
        })

        self.mse_loss = nn.MSELoss()
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(
        self,
        predictions: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Compute weighted multi-task loss.

        Args:
            predictions: Dict with 'age' (B,) and optionally 'sex_logits' (B, 2).
            targets: Dict with 'age_normalized' (B,) and 'sex' (B,).

        Returns:
            Dict with 'loss' (total), 'age_loss', 'sex_loss', and task weights.
        """
        losses = {}
        total_loss = torch.tensor(0.0, device=next(iter(predictions.values())).device)

        # Age regression loss (MSE with uncertainty weighting)
        if "age" in predictions and "age_normalized" in targets:
            age_loss = self.mse_loss(predictions["age"], targets["age_normalized"])
            precision = torch.exp(-self.log_vars["age"])
            weighted_age_loss = precision * age_loss + self.log_vars["age"]
            total_loss = total_loss + weighted_age_loss.squeeze()
            losses["age_loss"] = age_loss.detach()
            losses["age_weight"] = precision.detach().squeeze()

        # Sex classification loss (CE with uncertainty weighting)
        if "sex_logits" in predictions and "sex" in targets:
            sex_loss = self.ce_loss(predictions["sex_logits"], targets["sex"])
            precision = torch.exp(-self.log_vars["sex"])
            weighted_sex_loss = precision * sex_loss + self.log_vars["sex"]
            total_loss = total_loss + weighted_sex_loss.squeeze()
            losses["sex_loss"] = sex_loss.detach()
            losses["sex_weight"] = precision.detach().squeeze()

        losses["loss"] = total_loss
        return losses
