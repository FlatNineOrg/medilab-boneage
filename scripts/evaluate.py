#!/usr/bin/env python3
"""Evaluation script with detailed analysis.

Usage:
    python scripts/evaluate.py configs/default.yaml --checkpoint outputs/checkpoints/best.ckpt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch

from boneage.config import BoneAgeConfig
from boneage.data.datamodule import BoneAgeDataModule
from boneage.data.preprocessing import AGE_MEAN, AGE_STD
from boneage.models.bone_age_model import BoneAgeModel


def main():
    parser = argparse.ArgumentParser(description="Evaluate bone age model")
    parser.add_argument("config", type=Path, help="Path to config YAML")
    parser.add_argument("--checkpoint", "-c", type=Path, required=True, help="Model checkpoint")
    parser.add_argument("--output-dir", type=Path, default=Path("./evaluation"), help="Output dir")
    parser.add_argument("--split", type=str, default="test", choices=["test", "val"])
    args = parser.parse_args()

    cfg = BoneAgeConfig.from_yaml(args.config)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load model and data
    model = BoneAgeModel.load_from_checkpoint(str(args.checkpoint), config=cfg)
    model.eval()
    datamodule = BoneAgeDataModule(cfg)
    datamodule.setup()

    # Get predictions
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    loader = datamodule.test_dataloader() if args.split == "test" else datamodule.val_dataloader()

    all_preds = []
    all_targets = []
    all_sexes = []

    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device)
            sex = batch["sex"].to(device)
            outputs = model(image, sex)

            preds_months = outputs["age"].cpu().numpy() * AGE_STD + AGE_MEAN
            targets_months = batch["age_months"].numpy()

            all_preds.extend(preds_months.tolist())
            all_targets.extend(targets_months.tolist())
            all_sexes.extend(batch["sex"].numpy().tolist())

    preds = np.array(all_preds)
    targets = np.array(all_targets)
    sexes = np.array(all_sexes)

    # Overall metrics
    mae = np.mean(np.abs(preds - targets))
    rmse = np.sqrt(np.mean((preds - targets) ** 2))
    print(f"\n{'='*50}")
    print(f"Overall MAE:  {mae:.2f} months")
    print(f"Overall RMSE: {rmse:.2f} months")
    print(f"{'='*50}")

    # Subgroup analysis by sex
    for sex_val, sex_name in [(0, "Female"), (1, "Male")]:
        mask = sexes == sex_val
        if mask.sum() > 0:
            mae_sub = np.mean(np.abs(preds[mask] - targets[mask]))
            print(f"  {sex_name}: MAE = {mae_sub:.2f} months (n={mask.sum()})")

    # Subgroup analysis by age bracket
    brackets = [(0, 48), (48, 96), (96, 144), (144, 192), (192, 240)]
    print(f"\nAge bracket analysis:")
    for low, high in brackets:
        mask = (targets >= low) & (targets < high)
        if mask.sum() > 0:
            mae_sub = np.mean(np.abs(preds[mask] - targets[mask]))
            print(f"  {low//12}-{high//12} years: MAE = {mae_sub:.2f} months (n={mask.sum()})")

    # Save results
    results_df = pd.DataFrame({
        "true_age_months": targets,
        "predicted_age_months": preds,
        "error": preds - targets,
        "abs_error": np.abs(preds - targets),
        "sex": sexes,
    })
    results_df.to_csv(args.output_dir / "predictions.csv", index=False)
    print(f"\nResults saved to {args.output_dir}")


if __name__ == "__main__":
    main()
