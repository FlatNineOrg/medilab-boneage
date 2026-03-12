"""Image preprocessing utilities for bone age assessment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


# RSNA dataset z-score normalization constants (computed from training set)
RSNA_MEAN = 0.2019
RSNA_STD = 0.1732

# Age normalization: RSNA range is 1-228 months
AGE_MEAN = 127.3
AGE_STD = 41.2


def load_image(path: str | Path, target_size: int = 512) -> np.ndarray:
    """Load an image from file (PNG/JPEG/DICOM) and return as float32 array.

    Returns:
        np.ndarray of shape (H, W) with values in [0, 1].
    """
    path = Path(path)

    if path.suffix.lower() in (".dcm", ".dicom"):
        return _load_dicom(path, target_size)

    img = Image.open(path).convert("L")
    img = img.resize((target_size, target_size), Image.LANCZOS)
    return np.array(img, dtype=np.float32) / 255.0


def _load_dicom(path: Path, target_size: int) -> np.ndarray:
    """Load a DICOM file and return normalized float32 array."""
    try:
        import pydicom
    except ImportError:
        raise ImportError("pydicom is required for DICOM support: pip install boneage[dicom]")

    ds = pydicom.dcmread(str(path))
    pixel_array = ds.pixel_array.astype(np.float32)

    # Handle photometric interpretation
    if hasattr(ds, "PhotometricInterpretation"):
        if ds.PhotometricInterpretation == "MONOCHROME1":
            pixel_array = pixel_array.max() - pixel_array

    # Normalize to [0, 1]
    pmin, pmax = pixel_array.min(), pixel_array.max()
    if pmax > pmin:
        pixel_array = (pixel_array - pmin) / (pmax - pmin)
    else:
        pixel_array = np.zeros_like(pixel_array)

    # Resize
    img = Image.fromarray((pixel_array * 255).astype(np.uint8), mode="L")
    img = img.resize((target_size, target_size), Image.LANCZOS)
    return np.array(img, dtype=np.float32) / 255.0


def normalize_age(age_months: float) -> float:
    """Z-score normalize bone age in months."""
    return (age_months - AGE_MEAN) / AGE_STD


def denormalize_age(z_score: float) -> float:
    """Convert z-score back to months."""
    return z_score * AGE_STD + AGE_MEAN


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Apply z-score normalization to image using RSNA statistics."""
    return (image - RSNA_MEAN) / RSNA_STD
