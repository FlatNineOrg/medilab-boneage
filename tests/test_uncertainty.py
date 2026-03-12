"""Tests for uncertainty estimation."""

import numpy as np
import pytest

from boneage.inference.bias_correction import BiasCorrector
from boneage.inference.uncertainty import ConformalPredictor


def test_bias_corrector():
    corrector = BiasCorrector()

    # Simulated predictions with systematic bias
    predictions = np.array([100, 120, 140, 160, 180], dtype=np.float64)
    true_values = np.array([105, 125, 145, 165, 185], dtype=np.float64)  # 5 month bias

    corrector.fit(predictions, true_values)

    corrected = corrector.correct(100.0)
    assert abs(corrected - 105.0) < 1.0  # Should be close to 105


def test_bias_corrector_save_load(tmp_path):
    corrector = BiasCorrector()
    predictions = np.array([100, 120, 140], dtype=np.float64)
    true_values = np.array([102, 122, 142], dtype=np.float64)
    corrector.fit(predictions, true_values)

    path = str(tmp_path / "bias.npz")
    corrector.save(path)

    corrector2 = BiasCorrector()
    corrector2.load(path)
    assert abs(corrector2.slope - corrector.slope) < 1e-6


def test_conformal_predictor():
    cp = ConformalPredictor(alpha=0.1)

    # Calibrate with known errors
    predictions = np.array([100, 110, 120, 130, 140], dtype=np.float64)
    true_values = np.array([102, 108, 123, 128, 143], dtype=np.float64)

    cp.calibrate(predictions, true_values)
    assert cp.quantile is not None

    interval = cp.predict(120.0)
    assert interval["lower"] < 120.0
    assert interval["upper"] > 120.0
    assert interval["coverage_target"] == 0.9


def test_conformal_before_calibration():
    cp = ConformalPredictor()
    with pytest.raises(RuntimeError, match="calibrate"):
        cp.predict(100.0)
