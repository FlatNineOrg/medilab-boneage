"""Backbone factory using timm."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn


# Map of friendly names to timm model identifiers
BACKBONE_REGISTRY: dict[str, str] = {
    "convnext_tiny": "convnext_tiny.fb_in22k",
    "convnext_small": "convnext_small.fb_in22k",
    "convnext_base": "convnext_base.fb_in22k",
    "vit_small_patch16_224": "vit_small_patch16_224.augreg_in21k",
    "vit_small_patch16_384": "vit_small_patch16_384.augreg_in21k_ft_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "efficientnet_b4": "efficientnet_b4.ra2_in1k",
}


def create_backbone(
    name: str,
    pretrained: bool = True,
    in_channels: int = 1,
) -> tuple[nn.Module, int]:
    """Create a backbone model from timm.

    Args:
        name: Model name (key in BACKBONE_REGISTRY or raw timm name).
        pretrained: Whether to load pretrained weights.
        in_channels: Number of input channels (1 for grayscale).

    Returns:
        Tuple of (backbone module, feature dimension).
    """
    timm_name = BACKBONE_REGISTRY.get(name, name)

    model = timm.create_model(
        timm_name,
        pretrained=pretrained,
        in_chans=in_channels,
        num_classes=0,  # Remove classification head, return features
        global_pool="avg",
    )

    # Get feature dimension by running a dummy forward pass
    feature_dim = _get_feature_dim(model, in_channels)

    return model, feature_dim


def _get_feature_dim(model: nn.Module, in_channels: int) -> int:
    """Determine feature dimension via dummy forward pass."""
    model.eval()
    with torch.no_grad():
        dummy = torch.randn(1, in_channels, 224, 224)
        features = model(dummy)
    return features.shape[-1]


def get_backbone_for_gradcam(model: nn.Module, backbone_name: str) -> list[nn.Module]:
    """Return the target layers for GradCAM based on backbone architecture.

    For ConvNeXt: last stage's last block.
    For ViT: last attention block.
    For EfficientNet: last conv block.
    """
    if "convnext" in backbone_name:
        # ConvNeXt stages[-1][-1] is the last block of the last stage
        return [model.stages[-1].blocks[-1]]
    elif "vit" in backbone_name:
        return [model.blocks[-1].norm1]
    elif "efficientnet" in backbone_name:
        return [model.conv_head]
    else:
        # Generic fallback: try to get last sequential layer
        children = list(model.children())
        return [children[-2]] if len(children) > 1 else [children[-1]]
