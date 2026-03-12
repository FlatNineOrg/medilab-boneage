"""Tests for dataset and datamodule."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from boneage.data.dataset import BoneAgeDataset


@pytest.fixture
def sample_data(tmp_path):
    """Create sample dataset for testing."""
    image_dir = tmp_path / "images"
    image_dir.mkdir()

    # Create sample images
    n_samples = 10
    annotations = []
    for i in range(n_samples):
        img = Image.fromarray(
            np.random.randint(0, 255, (256, 256), dtype=np.uint8), mode="L"
        )
        img.save(str(image_dir / f"{i}.png"))
        annotations.append({
            "id": i,
            "boneage": np.random.uniform(12, 228),
            "male": np.random.choice([0, 1]),
        })

    df = pd.DataFrame(annotations)
    return df, image_dir


def test_dataset_creation(sample_data):
    df, image_dir = sample_data
    dataset = BoneAgeDataset(df, image_dir, image_size=128)
    assert len(dataset) == 10


def test_dataset_getitem(sample_data):
    df, image_dir = sample_data
    dataset = BoneAgeDataset(df, image_dir, image_size=128)

    item = dataset[0]
    assert "image" in item
    assert "age_months" in item
    assert "age_normalized" in item
    assert "sex" in item
    assert "id" in item

    assert item["image"].shape == (1, 128, 128)
    assert item["sex"].item() in (0, 1)


def test_dataset_with_val_transforms(sample_data):
    from boneage.data.augmentation import get_val_transforms

    df, image_dir = sample_data
    transform = get_val_transforms(image_size=128)
    dataset = BoneAgeDataset(df, image_dir, transform=transform, image_size=128)

    item = dataset[0]
    assert item["image"].shape == (1, 128, 128)
