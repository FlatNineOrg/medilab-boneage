"""Albumentations-based augmentation pipelines."""

from __future__ import annotations

import albumentations as A
from albumentations.pytorch import ToTensorV2

from boneage.config import AugmentationConfig


def get_train_transforms(cfg: AugmentationConfig, image_size: int = 512) -> A.Compose:
    """Build training augmentation pipeline."""
    tcfg = cfg.train
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Rotate(limit=tcfg.random_rotate, p=0.7, border_mode=0),
        A.RandomScale(scale_limit=(tcfg.random_scale[0] - 1, tcfg.random_scale[1] - 1), p=0.5),
        A.PadIfNeeded(min_height=image_size, min_width=image_size, border_mode=0),
        A.CenterCrop(image_size, image_size),
        A.HorizontalFlip(p=tcfg.horizontal_flip),
        A.RandomBrightnessContrast(
            brightness_limit=tcfg.brightness_contrast,
            contrast_limit=tcfg.brightness_contrast,
            p=0.5,
        ),
        A.GaussNoise(std_range=(0, tcfg.gaussian_noise), p=0.3),
        A.CoarseDropout(
            num_holes_range=(1, tcfg.coarse_dropout_max_holes),
            hole_height_range=(10, tcfg.coarse_dropout_max_height),
            hole_width_range=(10, tcfg.coarse_dropout_max_width),
            fill=0,
            p=0.3,
        ),
        A.Normalize(mean=[0.2019], std=[0.1732]),
        ToTensorV2(),
    ])


def get_val_transforms(image_size: int = 512) -> A.Compose:
    """Build validation/test augmentation pipeline (resize + normalize only)."""
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.2019], std=[0.1732]),
        ToTensorV2(),
    ])


def get_tta_transform(image_size: int, rotation: float, flip: bool) -> A.Compose:
    """Build a single TTA augmentation."""
    transforms = [A.Resize(image_size, image_size)]
    if abs(rotation) > 0:
        transforms.append(
            A.Rotate(limit=(rotation, rotation), p=1.0, border_mode=0)
        )
    if flip:
        transforms.append(A.HorizontalFlip(p=1.0))
    transforms.extend([
        A.Normalize(mean=[0.2019], std=[0.1732]),
        ToTensorV2(),
    ])
    return A.Compose(transforms)
