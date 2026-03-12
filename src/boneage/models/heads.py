"""Prediction heads for bone age model."""

from __future__ import annotations

import torch
import torch.nn as nn


class BoneAgeHead(nn.Module):
    """Multi-task head: age regression + optional sex classification.

    Takes backbone features + optional sex embedding, outputs age prediction
    and optionally sex logits (auxiliary task).
    """

    def __init__(
        self,
        feature_dim: int,
        dense_layers: list[int] = (256,),
        dropout: float = 0.2,
        sex_embedding_dim: int = 32,
        use_sex_input: bool = True,
        aux_sex_output: bool = True,
    ):
        super().__init__()
        self.use_sex_input = use_sex_input
        self.aux_sex_output = aux_sex_output

        # Sex embedding (male/female -> embedding vector)
        if use_sex_input:
            self.sex_embedding = nn.Embedding(2, sex_embedding_dim)
            input_dim = feature_dim + sex_embedding_dim
        else:
            self.sex_embedding = None
            input_dim = feature_dim

        # Dense layers
        layers: list[nn.Module] = []
        for hidden_dim in dense_layers:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            input_dim = hidden_dim
        self.dense = nn.Sequential(*layers)

        # Age regression head (outputs z-scored age)
        self.age_head = nn.Linear(input_dim, 1)

        # Auxiliary sex classification head
        if aux_sex_output:
            self.sex_head = nn.Linear(input_dim, 2)
        else:
            self.sex_head = None

    def forward(
        self, features: torch.Tensor, sex: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            features: Backbone features (B, feature_dim).
            sex: Sex labels (B,) as long tensor (0=female, 1=male).

        Returns:
            Dict with 'age' (B, 1) and optionally 'sex_logits' (B, 2).
        """
        x = features

        if self.use_sex_input and sex is not None:
            sex_emb = self.sex_embedding(sex)
            x = torch.cat([x, sex_emb], dim=-1)

        x = self.dense(x)

        outputs = {"age": self.age_head(x).squeeze(-1)}

        if self.aux_sex_output and self.sex_head is not None:
            outputs["sex_logits"] = self.sex_head(x)

        return outputs
