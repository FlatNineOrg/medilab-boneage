#!/usr/bin/env python3
"""Training script for bone age model.

Usage:
    python scripts/train.py configs/default.yaml
    python scripts/train.py configs/default.yaml --seed 42
    python scripts/train.py configs/default.yaml --resume checkpoints/last.ckpt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.loggers import CSVLogger

from boneage.config import BoneAgeConfig
from boneage.data.datamodule import BoneAgeDataModule
from boneage.models.bone_age_model import BoneAgeModel


def main():
    parser = argparse.ArgumentParser(description="Train bone age model")
    parser.add_argument("config", type=Path, help="Path to config YAML")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override")
    parser.add_argument("--resume", type=Path, default=None, help="Resume from checkpoint")
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs"), help="Output dir")
    args = parser.parse_args()

    cfg = BoneAgeConfig.from_yaml(args.config)
    if args.seed is not None:
        cfg.training.seed = args.seed

    pl.seed_everything(cfg.training.seed, workers=True)

    # Data
    datamodule = BoneAgeDataModule(cfg)

    # Model
    model = BoneAgeModel(cfg)

    # Callbacks
    callbacks = [
        ModelCheckpoint(
            dirpath=args.output_dir / "checkpoints",
            monitor=cfg.logging.monitor,
            mode="min",
            save_top_k=cfg.logging.save_top_k,
            filename="boneage-{epoch:02d}-{val/mae_months:.2f}",
            save_last=True,
        ),
        EarlyStopping(
            monitor=cfg.training.early_stopping.monitor,
            patience=cfg.training.early_stopping.patience,
            mode=cfg.training.early_stopping.mode,
        ),
        LearningRateMonitor(logging_interval="step"),
    ]

    # Logger
    logger = CSVLogger(save_dir=args.output_dir, name="logs")

    # Auto-detect accelerator
    import torch
    if torch.cuda.is_available():
        accelerator = "gpu"
    elif torch.backends.mps.is_available():
        accelerator = "mps"
    else:
        accelerator = "cpu"
    print(f"Using accelerator: {accelerator}")

    # Trainer
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=1,
        max_epochs=cfg.training.max_epochs,
        precision=cfg.training.precision,
        accumulate_grad_batches=cfg.training.accumulate_grad_batches,
        gradient_clip_val=cfg.training.gradient_clip_val,
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=cfg.logging.log_every_n_steps,
    )

    trainer.fit(model, datamodule=datamodule, ckpt_path=args.resume)

    # Test
    if trainer.checkpoint_callback and trainer.checkpoint_callback.best_model_path:
        print(f"\nBest model: {trainer.checkpoint_callback.best_model_path}")
        trainer.test(model, datamodule=datamodule, ckpt_path="best")


if __name__ == "__main__":
    main()
