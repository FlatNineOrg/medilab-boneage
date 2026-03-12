"""Tests for API schemas."""

from boneage.api.schemas import (
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)


def test_prediction_request_defaults():
    req = PredictionRequest()
    assert req.sex == "unknown"
    assert req.uncertainty is False
    assert req.explain is False


def test_prediction_response():
    resp = PredictionResponse(
        predicted_age_months=120.5,
        predicted_age_years=10.04,
        sex="male",
    )
    assert resp.predicted_age_months == 120.5
    assert resp.uncertainty_std is None


def test_health_response():
    resp = HealthResponse(status="ok", model_loaded=True, version="0.1.0")
    assert resp.status == "ok"
