"""Pydantic-validated configuration models."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    backbone: str = "convnext_tiny"
    pretrained: bool = True
    pretrained_source: Literal["imagenet1k", "imagenet22k", "radimagenet"] = "imagenet22k"
    input_size: int = 512
    in_channels: int = 1
    dense_layers: list[int] = Field(default_factory=lambda: [256])
    dropout: float = 0.2
    sex_embedding_dim: int = 32
    use_sex_input: bool = True
    aux_sex_output: bool = True


class DataConfig(BaseModel):
    data_dir: Path = Path("./data/rsna")
    image_dir: Path = Path("./data/rsna/images")
    annotation_file: Path = Path("./data/rsna/annotation.csv")
    num_workers: int = 4
    pin_memory: bool = True
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    seed: int = 42


class AugmentationTrainConfig(BaseModel):
    random_rotate: float = 15.0
    random_scale: tuple[float, float] = (0.9, 1.1)
    horizontal_flip: float = 0.5
    brightness_contrast: float = 0.2
    gaussian_noise: float = 0.01
    coarse_dropout_max_holes: int = 5
    coarse_dropout_max_height: int = 40
    coarse_dropout_max_width: int = 40


class AugmentationConfig(BaseModel):
    train: AugmentationTrainConfig = Field(default_factory=AugmentationTrainConfig)


class OptimizerConfig(BaseModel):
    name: str = "adamw"
    lr: float = 1e-4
    weight_decay: float = 0.05
    betas: tuple[float, float] = (0.9, 0.999)


class SchedulerConfig(BaseModel):
    name: str = "cosine_warmup"
    warmup_epochs: int = 5
    min_lr: float = 1e-6


class EarlyStoppingConfig(BaseModel):
    monitor: str = "val/mae_months"
    patience: int = 30
    mode: str = "min"


class TrainingConfig(BaseModel):
    max_epochs: int = 100
    precision: str = "16-mixed"
    batch_size: int = 16
    accumulate_grad_batches: int = 2
    gradient_clip_val: float = 1.0
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    early_stopping: EarlyStoppingConfig = Field(default_factory=EarlyStoppingConfig)
    seed: int = 42


class TTAConfig(BaseModel):
    enabled: bool = True
    rotations: list[float] = Field(default_factory=lambda: [-10, -5, 0, 5, 10])
    horizontal_flip: bool = True


class MCDropoutConfig(BaseModel):
    enabled: bool = True
    num_samples: int = 30


class BiasConfig(BaseModel):
    enabled: bool = True


class ConformalConfig(BaseModel):
    enabled: bool = True
    alpha: float = 0.1


class InferenceConfig(BaseModel):
    tta: TTAConfig = Field(default_factory=TTAConfig)
    mc_dropout: MCDropoutConfig = Field(default_factory=MCDropoutConfig)
    bias_correction: BiasConfig = Field(default_factory=BiasConfig)
    conformal: ConformalConfig = Field(default_factory=ConformalConfig)


class LoggingConfig(BaseModel):
    project: str = "boneage"
    log_every_n_steps: int = 10
    save_top_k: int = 3
    monitor: str = "val/mae_months"


class BoneAgeConfig(BaseModel):
    model: ModelConfig = Field(default_factory=ModelConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    augmentation: AugmentationConfig = Field(default_factory=AugmentationConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> BoneAgeConfig:
        """Load config from a YAML file, with defaults for missing fields."""
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        return cls.model_validate(raw)

    @classmethod
    def from_yamls(cls, *paths: str | Path) -> BoneAgeConfig:
        """Load and merge multiple YAML configs (later files override earlier)."""
        merged: dict = {}
        for path in paths:
            with open(path) as f:
                raw = yaml.safe_load(f) or {}
            merged = _deep_merge(merged, raw)
        return cls.model_validate(merged)

    def to_yaml(self, path: str | Path) -> None:
        data = self.model_dump()
        _make_yaml_safe(data)
        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)


def _make_yaml_safe(obj: dict) -> None:
    """Recursively convert Path/tuple objects for safe YAML serialization."""
    for key, value in obj.items():
        if isinstance(value, Path):
            obj[key] = str(value)
        elif isinstance(value, tuple):
            obj[key] = list(value)
        elif isinstance(value, dict):
            _make_yaml_safe(value)


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result
