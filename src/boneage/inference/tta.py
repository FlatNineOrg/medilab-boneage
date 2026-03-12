"""Test-Time Augmentation for bone age prediction."""

from __future__ import annotations

import numpy as np
import torch

from boneage.config import TTAConfig
from boneage.data.augmentation import get_tta_transform
from boneage.data.preprocessing import AGE_MEAN, AGE_STD


def tta_predict(
    model: torch.nn.Module,
    image: np.ndarray,
    sex: torch.Tensor,
    config: TTAConfig,
    image_size: int = 512,
    device: str = "cpu",
) -> dict:
    """Run TTA prediction by averaging over augmented views.

    Args:
        model: Trained BoneAgeModel in eval mode.
        image: Raw image as float32 array (H, W) in [0, 1].
        sex: Sex tensor (1,).
        config: TTA configuration.
        image_size: Target image size.
        device: Device to use.

    Returns:
        Dict with mean prediction and individual predictions.
    """
    model.eval()
    predictions = []

    # Generate all augmentation combinations
    augmentations = []
    for rotation in config.rotations:
        augmentations.append((rotation, False))
        if config.horizontal_flip:
            augmentations.append((rotation, True))

    image_3ch = np.stack([image] * 3, axis=-1)

    with torch.no_grad():
        for rotation, flip in augmentations:
            transform = get_tta_transform(image_size, rotation, flip)
            augmented = transform(image=image_3ch)
            img_tensor = augmented["image"][:1].unsqueeze(0).to(device)

            outputs = model(img_tensor, sex.to(device))
            age_z = outputs["age"].item()
            age_months = age_z * AGE_STD + AGE_MEAN
            predictions.append(age_months)

    predictions_arr = np.array(predictions)

    return {
        "predicted_age_months": float(predictions_arr.mean()),
        "tta_std": float(predictions_arr.std()),
        "tta_predictions": predictions,
        "num_augmentations": len(augmentations),
    }
