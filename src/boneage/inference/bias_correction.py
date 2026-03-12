"""Post-hoc bias correction for bone age predictions."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression


class BiasCorrector:
    """Linear bias correction learned from training set residuals.

    Fits a simple linear model: corrected = a * predicted + b
    to minimize residuals on the training set.
    """

    def __init__(self):
        self.model: LinearRegression | None = None
        self.bias: float = 0.0
        self.slope: float = 1.0

    def fit(self, predictions: np.ndarray, true_values: np.ndarray) -> None:
        """Fit bias correction on training/validation predictions.

        Args:
            predictions: Raw model predictions in months (N,).
            true_values: True bone ages in months (N,).
        """
        self.model = LinearRegression()
        self.model.fit(predictions.reshape(-1, 1), true_values)
        self.slope = float(self.model.coef_[0])
        self.bias = float(self.model.intercept_)

    def correct(self, prediction: float | np.ndarray) -> float | np.ndarray:
        """Apply bias correction to prediction(s).

        Args:
            prediction: Raw prediction(s) in months.

        Returns:
            Bias-corrected prediction(s).
        """
        if self.model is None:
            return prediction
        arr = np.atleast_1d(prediction)
        corrected = self.model.predict(arr.reshape(-1, 1))
        if isinstance(prediction, (int, float)):
            return float(corrected[0])
        return corrected.flatten()

    def save(self, path: str) -> None:
        """Save correction parameters."""
        np.savez(path, slope=self.slope, bias=self.bias)

    def load(self, path: str) -> None:
        """Load correction parameters."""
        data = np.load(path)
        self.slope = float(data["slope"])
        self.bias = float(data["bias"])
        self.model = LinearRegression()
        self.model.coef_ = np.array([self.slope])
        self.model.intercept_ = self.bias
