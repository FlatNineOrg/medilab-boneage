"""Tests for preprocessing utilities."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from boneage.data.preprocessing import (
    AGE_MEAN,
    AGE_STD,
    denormalize_age,
    load_image,
    normalize_age,
    normalize_image,
)


def test_normalize_denormalize_age():
    age = 120.0
    z = normalize_age(age)
    recovered = denormalize_age(z)
    assert abs(recovered - age) < 1e-5


def test_normalize_age_values():
    z = normalize_age(AGE_MEAN)
    assert abs(z) < 1e-5


def test_normalize_image():
    image = np.ones((64, 64), dtype=np.float32) * 0.5
    normalized = normalize_image(image)
    assert normalized.shape == (64, 64)
    # Should be close to (0.5 - RSNA_MEAN) / RSNA_STD
    expected = (0.5 - 0.2019) / 0.1732
    assert abs(normalized[0, 0] - expected) < 1e-4


def test_load_image_png(tmp_path):
    # Create a test PNG image
    img = Image.fromarray(np.random.randint(0, 255, (256, 256), dtype=np.uint8), mode="L")
    img_path = tmp_path / "test.png"
    img.save(str(img_path))

    loaded = load_image(img_path, target_size=128)
    assert loaded.shape == (128, 128)
    assert loaded.dtype == np.float32
    assert 0 <= loaded.min() <= loaded.max() <= 1.0


def test_load_image_resize(tmp_path):
    img = Image.fromarray(np.random.randint(0, 255, (512, 512), dtype=np.uint8), mode="L")
    img_path = tmp_path / "test.png"
    img.save(str(img_path))

    loaded = load_image(img_path, target_size=256)
    assert loaded.shape == (256, 256)
