"""Tests for model components."""

import pytest
import torch

from boneage.config import BoneAgeConfig
from boneage.models.heads import BoneAgeHead
from boneage.models.losses import MultiTaskLoss


def test_bone_age_head():
    head = BoneAgeHead(
        feature_dim=768,
        dense_layers=[256],
        dropout=0.2,
        sex_embedding_dim=32,
        use_sex_input=True,
        aux_sex_output=True,
    )

    features = torch.randn(4, 768)
    sex = torch.tensor([0, 1, 0, 1])
    outputs = head(features, sex)

    assert "age" in outputs
    assert "sex_logits" in outputs
    assert outputs["age"].shape == (4,)
    assert outputs["sex_logits"].shape == (4, 2)


def test_bone_age_head_no_sex():
    head = BoneAgeHead(
        feature_dim=768,
        dense_layers=[256],
        use_sex_input=False,
        aux_sex_output=False,
    )

    features = torch.randn(4, 768)
    outputs = head(features)

    assert "age" in outputs
    assert "sex_logits" not in outputs


def test_multi_task_loss():
    loss_fn = MultiTaskLoss(tasks=["age", "sex"])

    predictions = {
        "age": torch.randn(4),
        "sex_logits": torch.randn(4, 2),
    }
    targets = {
        "age_normalized": torch.randn(4),
        "sex": torch.tensor([0, 1, 0, 1]),
    }

    losses = loss_fn(predictions, targets)
    assert "loss" in losses
    assert "age_loss" in losses
    assert "sex_loss" in losses
    assert losses["loss"].requires_grad


def test_multi_task_loss_age_only():
    loss_fn = MultiTaskLoss(tasks=["age"])

    predictions = {"age": torch.randn(4)}
    targets = {"age_normalized": torch.randn(4)}

    losses = loss_fn(predictions, targets)
    assert "loss" in losses
    assert "age_loss" in losses
    assert "sex_loss" not in losses
