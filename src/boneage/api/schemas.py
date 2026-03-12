"""Pydantic schemas for the FastAPI endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    sex: str = Field("unknown", description="Patient sex: 'male', 'female', or 'unknown'")
    uncertainty: bool = Field(False, description="Whether to estimate prediction uncertainty")
    explain: bool = Field(False, description="Whether to generate GradCAM heatmap")


class PredictionResponse(BaseModel):
    predicted_age_months: float
    predicted_age_years: float
    sex: str
    uncertainty_std: float | None = None
    confidence_interval: list[float] | None = None
    predicted_sex_confidence: dict[str, float] | None = None
    gradcam_available: bool = False


class BatchPredictionRequest(BaseModel):
    sexes: list[str] = Field(default_factory=list, description="Sex for each image in order")


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str = "ok"
    model_loaded: bool = False
    version: str = ""
