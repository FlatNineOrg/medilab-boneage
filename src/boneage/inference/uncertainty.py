"""Uncertainty estimation via MC Dropout and conformal prediction."""

from __future__ import annotations

import numpy as np
import torch

from boneage.data.preprocessing import AGE_MEAN, AGE_STD


def mc_dropout_predict(
    model: torch.nn.Module,
    image: torch.Tensor,
    sex: torch.Tensor,
    num_samples: int = 30,
) -> dict:
    """Run MC Dropout for uncertainty estimation.

    Enables dropout during inference and runs multiple forward passes
    to estimate predictive uncertainty.

    Args:
        model: BoneAgeModel (will enable dropout).
        image: Preprocessed image tensor (1, C, H, W).
        sex: Sex tensor (1,).
        num_samples: Number of stochastic forward passes.

    Returns:
        Dict with uncertainty statistics.
    """
    model.eval()
    model.enable_mc_dropout()

    predictions = []
    with torch.no_grad():
        for _ in range(num_samples):
            outputs = model(image, sex)
            age_z = outputs["age"].item()
            age_months = age_z * AGE_STD + AGE_MEAN
            predictions.append(age_months)

    model.eval()  # Disable dropout again

    predictions_arr = np.array(predictions)
    mean = float(predictions_arr.mean())
    std = float(predictions_arr.std())

    return {
        "predicted_age_months": mean,
        "uncertainty_std": std,
        "confidence_interval": [mean - 1.645 * std, mean + 1.645 * std],  # 90% CI
        "mc_predictions": predictions,
    }


class ConformalPredictor:
    """Conformal prediction for calibrated prediction intervals.

    Uses split conformal prediction to produce prediction intervals
    with guaranteed coverage.
    """

    def __init__(self, alpha: float = 0.1):
        """
        Args:
            alpha: Miscoverage rate (0.1 = 90% coverage).
        """
        self.alpha = alpha
        self.calibration_scores: np.ndarray | None = None
        self.quantile: float | None = None

    def calibrate(self, predictions: np.ndarray, true_values: np.ndarray) -> None:
        """Calibrate on a held-out calibration set.

        Args:
            predictions: Model predictions in months (N,).
            true_values: True bone ages in months (N,).
        """
        self.calibration_scores = np.abs(predictions - true_values)
        n = len(self.calibration_scores)
        # Conformal quantile with finite-sample correction
        q_level = np.ceil((n + 1) * (1 - self.alpha)) / n
        self.quantile = float(np.quantile(self.calibration_scores, min(q_level, 1.0)))

    def predict(self, point_prediction: float) -> dict:
        """Get prediction interval for a point prediction.

        Args:
            point_prediction: Model's point prediction in months.

        Returns:
            Dict with lower, upper bounds and interval width.
        """
        if self.quantile is None:
            raise RuntimeError("Must call calibrate() before predict()")

        return {
            "lower": point_prediction - self.quantile,
            "upper": point_prediction + self.quantile,
            "width": 2 * self.quantile,
            "coverage_target": 1 - self.alpha,
        }
