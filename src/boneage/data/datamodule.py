"""Lightning DataModule for bone age datasets."""

from __future__ import annotations

import pandas as pd
import pytorch_lightning as pl
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from boneage.config import BoneAgeConfig
from boneage.data.augmentation import get_train_transforms, get_val_transforms
from boneage.data.dataset import BoneAgeDataset


class BoneAgeDataModule(pl.LightningDataModule):
    """Lightning DataModule for RSNA bone age dataset."""

    def __init__(self, config: BoneAgeConfig):
        super().__init__()
        self.cfg = config
        self.train_df: pd.DataFrame | None = None
        self.val_df: pd.DataFrame | None = None
        self.test_df: pd.DataFrame | None = None

    def setup(self, stage: str | None = None) -> None:
        df = pd.read_csv(self.cfg.data.annotation_file)

        # Ensure required columns exist
        required_cols = {"id", "boneage", "male"}
        if not required_cols.issubset(df.columns):
            raise ValueError(f"Annotation CSV must contain columns: {required_cols}")

        # Split: train / val / test
        seed = self.cfg.data.seed
        test_size = self.cfg.data.test_split
        val_size = self.cfg.data.val_split / (1 - test_size)

        train_val_df, self.test_df = train_test_split(
            df, test_size=test_size, random_state=seed, stratify=df["male"]
        )
        self.train_df, self.val_df = train_test_split(
            train_val_df, test_size=val_size, random_state=seed, stratify=train_val_df["male"]
        )

    def train_dataloader(self) -> DataLoader:
        transform = get_train_transforms(self.cfg.augmentation, self.cfg.model.input_size)
        dataset = BoneAgeDataset(
            self.train_df,
            self.cfg.data.image_dir,
            transform=transform,
            image_size=self.cfg.model.input_size,
        )
        return DataLoader(
            dataset,
            batch_size=self.cfg.training.batch_size,
            shuffle=True,
            num_workers=self.cfg.data.num_workers,
            pin_memory=self.cfg.data.pin_memory,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader:
        transform = get_val_transforms(self.cfg.model.input_size)
        dataset = BoneAgeDataset(
            self.val_df,
            self.cfg.data.image_dir,
            transform=transform,
            image_size=self.cfg.model.input_size,
        )
        return DataLoader(
            dataset,
            batch_size=self.cfg.training.batch_size,
            shuffle=False,
            num_workers=self.cfg.data.num_workers,
            pin_memory=self.cfg.data.pin_memory,
        )

    def test_dataloader(self) -> DataLoader:
        transform = get_val_transforms(self.cfg.model.input_size)
        dataset = BoneAgeDataset(
            self.test_df,
            self.cfg.data.image_dir,
            transform=transform,
            image_size=self.cfg.model.input_size,
        )
        return DataLoader(
            dataset,
            batch_size=self.cfg.training.batch_size,
            shuffle=False,
            num_workers=self.cfg.data.num_workers,
            pin_memory=self.cfg.data.pin_memory,
        )
