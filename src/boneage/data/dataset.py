"""PyTorch Dataset for bone age assessment."""

from __future__ import annotations

from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from boneage.data.preprocessing import load_image, normalize_age


class BoneAgeDataset(Dataset):
    """Dataset for bone age prediction from hand X-rays.

    Expects a CSV with columns: id, boneage (months), male (0/1), and
    images as {image_dir}/{id}.png.
    """

    def __init__(
        self,
        annotations: pd.DataFrame,
        image_dir: str | Path,
        transform: A.Compose | None = None,
        image_size: int = 512,
    ):
        self.annotations = annotations.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.annotations.iloc[idx]

        # Load image
        image_id = row["id"]
        image_path = self._find_image(image_id)
        image = load_image(image_path, self.image_size)

        # Convert to 3-channel for albumentations (H, W, C)
        image = np.stack([image] * 3, axis=-1)

        # Apply augmentations
        if self.transform:
            transformed = self.transform(image=image)
            image_tensor = transformed["image"]
        else:
            image_tensor = torch.from_numpy(image.transpose(2, 0, 1))

        # Use only first channel (grayscale)
        image_tensor = image_tensor[:1]

        # Labels
        age_months = float(row["boneage"])
        age_normalized = normalize_age(age_months)
        sex = int(row["male"])

        return {
            "image": image_tensor,
            "age_months": torch.tensor(age_months, dtype=torch.float32),
            "age_normalized": torch.tensor(age_normalized, dtype=torch.float32),
            "sex": torch.tensor(sex, dtype=torch.long),
            "id": str(image_id),
        }

    def _find_image(self, image_id) -> Path:
        """Find image file, trying common extensions."""
        # Normalize id: convert float 0.0 -> "0", keep strings as-is
        if isinstance(image_id, float) and image_id == int(image_id):
            image_id = int(image_id)
        for ext in (".png", ".jpg", ".jpeg", ".bmp"):
            path = self.image_dir / f"{image_id}{ext}"
            if path.exists():
                return path
        raise FileNotFoundError(
            f"No image found for id={image_id} in {self.image_dir}"
        )
