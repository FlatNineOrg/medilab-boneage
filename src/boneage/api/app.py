"""FastAPI application for bone age prediction."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from boneage.api.routes import router
from boneage.config import BoneAgeConfig
from boneage.inference.predictor import Predictor

_predictor: Predictor | None = None


def get_predictor() -> Predictor:
    """Get or create the global predictor instance."""
    global _predictor
    if _predictor is None:
        config_path = os.environ.get("BONEAGE_CONFIG_PATH")
        model_path = os.environ.get("BONEAGE_MODEL_PATH")

        cfg = BoneAgeConfig.from_yaml(config_path) if config_path else BoneAgeConfig()
        _predictor = Predictor(cfg, model_path=model_path)
    return _predictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup."""
    get_predictor()
    yield


app = FastAPI(
    title="BoneAge API",
    description="Bone age assessment from pediatric hand X-rays",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(router, prefix="/api/v1")
