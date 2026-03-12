"""FastAPI route definitions."""

from __future__ import annotations

import io
import base64
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Form, UploadFile

from boneage.api.schemas import (
    BatchPredictionResponse,
    HealthResponse,
    PredictionResponse,
)

router = APIRouter()


def _get_predictor():
    """Get the global predictor instance (lazy-loaded)."""
    from boneage.api.app import get_predictor

    return get_predictor()


def _parse_sex(sex: str) -> int:
    sex = sex.strip().lower()
    if sex in ("male", "m", "1"):
        return 1
    elif sex in ("female", "f", "0"):
        return 0
    return -1


@router.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    from boneage import __version__

    predictor = _get_predictor()
    return HealthResponse(
        status="ok",
        model_loaded=predictor is not None and predictor.model is not None,
        version=__version__,
    )


@router.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(...),
    sex: str = Form("unknown"),
    uncertainty: bool = Form(False),
    explain: bool = Form(False),
):
    """Predict bone age from an uploaded hand X-ray image."""
    predictor = _get_predictor()

    # Save uploaded file to temp location
    with tempfile.NamedTemporaryFile(suffix=_get_suffix(file.filename), delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        result = predictor.predict(
            image_path=tmp_path,
            sex=_parse_sex(sex),
            with_uncertainty=uncertainty,
            with_gradcam=explain,
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    return PredictionResponse(
        predicted_age_months=result["predicted_age_months"],
        predicted_age_years=result["predicted_age_years"],
        sex=result["sex"],
        uncertainty_std=result.get("uncertainty_std"),
        confidence_interval=result.get("confidence_interval"),
        predicted_sex_confidence=result.get("predicted_sex_confidence"),
        gradcam_available="gradcam_heatmap" in result,
    )


@router.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    files: list[UploadFile] = File(...),
    sexes: str = Form(""),
):
    """Predict bone age for multiple images."""
    predictor = _get_predictor()

    sex_list = [s.strip() for s in sexes.split(",")] if sexes else []
    while len(sex_list) < len(files):
        sex_list.append("unknown")

    predictions = []
    for uploaded_file, sex in zip(files, sex_list):
        with tempfile.NamedTemporaryFile(
            suffix=_get_suffix(uploaded_file.filename), delete=False
        ) as tmp:
            content = await uploaded_file.read()
            tmp.write(content)
            tmp_path = Path(tmp.name)

        try:
            result = predictor.predict(
                image_path=tmp_path,
                sex=_parse_sex(sex),
            )
        finally:
            tmp_path.unlink(missing_ok=True)

        predictions.append(
            PredictionResponse(
                predicted_age_months=result["predicted_age_months"],
                predicted_age_years=result["predicted_age_years"],
                sex=result["sex"],
            )
        )

    return BatchPredictionResponse(predictions=predictions)


@router.post("/explain")
async def explain(
    file: UploadFile = File(...),
    sex: str = Form("unknown"),
):
    """Generate GradCAM explanation for a prediction."""
    predictor = _get_predictor()

    with tempfile.NamedTemporaryFile(suffix=_get_suffix(file.filename), delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        result = predictor.predict(
            image_path=tmp_path,
            sex=_parse_sex(sex),
            with_gradcam=True,
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    # Encode heatmap as base64 PNG
    heatmap = result.get("gradcam_heatmap")
    heatmap_b64 = None
    if heatmap is not None:
        from PIL import Image
        import numpy as np

        heatmap_img = Image.fromarray((heatmap * 255).astype(np.uint8))
        buf = io.BytesIO()
        heatmap_img.save(buf, format="PNG")
        heatmap_b64 = base64.b64encode(buf.getvalue()).decode()

    return {
        "predicted_age_months": result["predicted_age_months"],
        "predicted_age_years": result["predicted_age_years"],
        "sex": result["sex"],
        "gradcam_heatmap_base64": heatmap_b64,
    }


def _get_suffix(filename: str | None) -> str:
    if filename:
        return Path(filename).suffix or ".png"
    return ".png"
