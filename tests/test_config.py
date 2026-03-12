"""Tests for configuration system."""

import tempfile
from pathlib import Path

import pytest

from boneage.config import BoneAgeConfig


def test_default_config():
    cfg = BoneAgeConfig()
    assert cfg.model.backbone == "convnext_tiny"
    assert cfg.model.input_size == 512
    assert cfg.training.max_epochs == 100
    assert cfg.training.optimizer.lr == 1e-4


def test_config_from_yaml(tmp_path):
    yaml_content = """
model:
  backbone: vit_small_patch16_224
  input_size: 384
training:
  max_epochs: 50
"""
    config_path = tmp_path / "test.yaml"
    config_path.write_text(yaml_content)

    cfg = BoneAgeConfig.from_yaml(config_path)
    assert cfg.model.backbone == "vit_small_patch16_224"
    assert cfg.model.input_size == 384
    assert cfg.training.max_epochs == 50
    # Defaults should still be set
    assert cfg.model.dropout == 0.2
    assert cfg.training.optimizer.lr == 1e-4


def test_config_merge(tmp_path):
    base_yaml = """
model:
  backbone: convnext_tiny
  input_size: 512
training:
  max_epochs: 100
"""
    override_yaml = """
training:
  max_epochs: 50
  batch_size: 8
"""
    base_path = tmp_path / "base.yaml"
    base_path.write_text(base_yaml)
    override_path = tmp_path / "override.yaml"
    override_path.write_text(override_yaml)

    cfg = BoneAgeConfig.from_yamls(base_path, override_path)
    assert cfg.model.backbone == "convnext_tiny"
    assert cfg.training.max_epochs == 50
    assert cfg.training.batch_size == 8


def test_config_roundtrip(tmp_path):
    cfg = BoneAgeConfig()
    output_path = tmp_path / "output.yaml"
    cfg.to_yaml(output_path)

    cfg2 = BoneAgeConfig.from_yaml(output_path)
    assert cfg.model.backbone == cfg2.model.backbone
    assert cfg.training.max_epochs == cfg2.training.max_epochs


def test_config_validation():
    cfg = BoneAgeConfig(model={"backbone": "custom_model", "dropout": 0.5})
    assert cfg.model.dropout == 0.5
    assert cfg.model.backbone == "custom_model"
