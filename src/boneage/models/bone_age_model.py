"""Main Lightning Module for bone age prediction."""

from __future__ import annotations

import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from boneage.config import BoneAgeConfig
from boneage.data.preprocessing import AGE_MEAN, AGE_STD
from boneage.models.backbone import create_backbone
from boneage.models.heads import BoneAgeHead
from boneage.models.losses import MultiTaskLoss
from boneage.models.metrics import MAEMonths, RMSEMonths


class BoneAgeModel(pl.LightningModule):
    """Lightning Module for bone age prediction.

    Architecture:
        backbone (ConvNeXt/ViT/etc.) -> global avg pool -> dense head -> age regression
        Optional: sex embedding input + sex classification auxiliary task
    """

    def __init__(self, config: BoneAgeConfig):
        super().__init__()
        self.save_hyperparameters({"config": config.model_dump()})
        self.cfg = config

        # Backbone
        self.backbone, feature_dim = create_backbone(
            name=config.model.backbone,
            pretrained=config.model.pretrained,
            in_channels=config.model.in_channels,
        )

        # Multi-task head
        self.head = BoneAgeHead(
            feature_dim=feature_dim,
            dense_layers=config.model.dense_layers,
            dropout=config.model.dropout,
            sex_embedding_dim=config.model.sex_embedding_dim,
            use_sex_input=config.model.use_sex_input,
            aux_sex_output=config.model.aux_sex_output,
        )

        # Loss
        tasks = ["age"]
        if config.model.aux_sex_output:
            tasks.append("sex")
        self.criterion = MultiTaskLoss(tasks=tasks)

        # Metrics
        self.train_mae = MAEMonths()
        self.val_mae = MAEMonths()
        self.test_mae = MAEMonths()
        self.test_rmse = RMSEMonths()

    def forward(
        self, image: torch.Tensor, sex: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        features = self.backbone(image)
        return self.head(features, sex)

    def _shared_step(self, batch: dict[str, torch.Tensor]) -> tuple[dict, dict]:
        image = batch["image"]
        sex = batch["sex"]
        predictions = self(image, sex)
        targets = {
            "age_normalized": batch["age_normalized"],
            "sex": batch["sex"],
        }
        losses = self.criterion(predictions, targets)
        return predictions, losses

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        predictions, losses = self._shared_step(batch)

        self.train_mae.update(predictions["age"], batch["age_months"])
        self.log("train/loss", losses["loss"], prog_bar=True)
        self.log("train/age_loss", losses["age_loss"])
        if "sex_loss" in losses:
            self.log("train/sex_loss", losses["sex_loss"])
            self.log("train/age_weight", losses["age_weight"])
            self.log("train/sex_weight", losses["sex_weight"])
        self.log("train/mae_months", self.train_mae, on_step=False, on_epoch=True, prog_bar=True)

        return losses["loss"]

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        predictions, losses = self._shared_step(batch)

        self.val_mae.update(predictions["age"], batch["age_months"])
        self.log("val/loss", losses["loss"], prog_bar=True)
        self.log("val/age_loss", losses["age_loss"])
        self.log("val/mae_months", self.val_mae, on_step=False, on_epoch=True, prog_bar=True)

    def test_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        predictions, losses = self._shared_step(batch)

        self.test_mae.update(predictions["age"], batch["age_months"])
        self.test_rmse.update(predictions["age"], batch["age_months"])
        self.log("test/loss", losses["loss"])
        self.log("test/mae_months", self.test_mae, on_step=False, on_epoch=True)
        self.log("test/rmse_months", self.test_rmse, on_step=False, on_epoch=True)

    def predict_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> dict[str, torch.Tensor]:
        predictions = self(batch["image"], batch["sex"])
        # Denormalize age predictions
        predictions["age_months"] = predictions["age"] * AGE_STD + AGE_MEAN
        return predictions

    def configure_optimizers(self):
        opt_cfg = self.cfg.training.optimizer
        sched_cfg = self.cfg.training.scheduler

        # Separate backbone and head parameters for potential differential LR
        backbone_params = list(self.backbone.parameters())
        head_params = list(self.head.parameters()) + list(self.criterion.parameters())

        optimizer = AdamW(
            [
                {"params": backbone_params, "lr": opt_cfg.lr * 0.1},  # Lower LR for pretrained
                {"params": head_params, "lr": opt_cfg.lr},
            ],
            weight_decay=opt_cfg.weight_decay,
            betas=opt_cfg.betas,
        )

        # Cosine annealing with linear warmup
        warmup = LinearLR(
            optimizer,
            start_factor=0.01,
            total_iters=sched_cfg.warmup_epochs,
        )
        cosine = CosineAnnealingLR(
            optimizer,
            T_max=self.cfg.training.max_epochs - sched_cfg.warmup_epochs,
            eta_min=sched_cfg.min_lr,
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[sched_cfg.warmup_epochs],
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }

    def enable_mc_dropout(self) -> None:
        """Enable dropout layers during inference for MC Dropout."""
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train()
