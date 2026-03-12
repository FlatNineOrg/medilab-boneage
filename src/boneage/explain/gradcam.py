"""GradCAM visualization for bone age models."""

from __future__ import annotations

import numpy as np
import torch

from boneage.models.backbone import get_backbone_for_gradcam


def generate_gradcam(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    backbone_name: str,
) -> np.ndarray:
    """Generate GradCAM heatmap for a bone age prediction.

    Args:
        model: BoneAgeModel.
        image_tensor: Preprocessed image (1, C, H, W).
        backbone_name: Name of the backbone architecture.

    Returns:
        Heatmap as float32 array (H, W) in [0, 1].
    """
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.model_targets import RawScoresOutputTarget
    except ImportError:
        raise ImportError(
            "pytorch-grad-cam is required for explainability: pip install boneage[explain]"
        )

    target_layers = get_backbone_for_gradcam(model.backbone, backbone_name)

    # Wrapper that extracts age prediction for GradCAM
    class AgeWrapper(torch.nn.Module):
        def __init__(self, full_model):
            super().__init__()
            self.full_model = full_model

        def forward(self, x):
            # Run with default sex=0
            sex = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
            outputs = self.full_model(x, sex)
            return outputs["age"].unsqueeze(-1)

    wrapper = AgeWrapper(model)

    cam = GradCAM(model=wrapper, target_layers=target_layers)
    targets = [RawScoresOutputTarget()]

    grayscale_cam = cam(input_tensor=image_tensor, targets=targets)
    return grayscale_cam[0]


def generate_attention_map(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
) -> np.ndarray:
    """Generate attention map for ViT-based models.

    Extracts attention weights from the last transformer block.

    Args:
        model: BoneAgeModel with ViT backbone.
        image_tensor: Preprocessed image (1, C, H, W).

    Returns:
        Attention map as float32 array (H, W) in [0, 1].
    """
    attention_maps = []

    def hook_fn(module, input, output):
        # ViT attention output
        attention_maps.append(output)

    # Register hook on the last attention layer
    backbone = model.backbone
    hook = backbone.blocks[-1].attn.register_forward_hook(hook_fn)

    with torch.no_grad():
        model(image_tensor, torch.zeros(1, dtype=torch.long, device=image_tensor.device))

    hook.remove()

    if not attention_maps:
        raise RuntimeError("No attention maps captured. Is this a ViT model?")

    # Average attention across heads, take CLS token attention
    attn = attention_maps[0]
    if isinstance(attn, tuple):
        attn = attn[0]

    # Shape: (B, num_heads, seq_len, seq_len)
    attn_avg = attn.mean(dim=1)  # Average over heads
    cls_attn = attn_avg[0, 0, 1:]  # CLS token to patch tokens

    # Reshape to spatial grid
    num_patches = cls_attn.shape[0]
    grid_size = int(num_patches**0.5)
    attn_map = cls_attn.reshape(grid_size, grid_size).cpu().numpy()

    # Normalize to [0, 1]
    attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)

    return attn_map
