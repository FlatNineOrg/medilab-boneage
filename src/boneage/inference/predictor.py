"""Single-image prediction pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from boneage.config import BoneAgeConfig
from boneage.data.preprocessing import AGE_MEAN, AGE_STD, load_image
from boneage.data.augmentation import get_val_transforms


class Predictor:
    """High-level predictor for bone age assessment."""

    def __init__(
        self,
        config: BoneAgeConfig,
        model_path: str | Path | None = None,
        device: str | None = None,
    ):
        self.cfg = config
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._load_model(model_path)
        self.transform = get_val_transforms(config.model.input_size)

    def _load_model(self, model_path: str | Path | None):
        from boneage.models.bone_age_model import BoneAgeModel

        if model_path is None:
            model_path = self._download_default_weights()

        model = BoneAgeModel.load_from_checkpoint(
            str(model_path), config=self.cfg, map_location=self.device
        )
        model.eval()
        model.to(self.device)
        return model

    def _download_default_weights(self) -> Path:
        """Download default model weights from HuggingFace Hub."""
        from huggingface_hub import hf_hub_download

        cache_dir = Path.home() / ".cache" / "boneage"
        cache_dir.mkdir(parents=True, exist_ok=True)

        path = hf_hub_download(
            repo_id="mikerubini/boneage",
            filename="boneage-convnext-tiny-v0.1.ckpt",
            cache_dir=cache_dir,
        )
        return Path(path)

    def predict(
        self,
        image_path: str | Path,
        sex: int = -1,
        with_uncertainty: bool = False,
        with_gradcam: bool = False,
    ) -> dict:
        """Predict bone age from an image.

        Args:
            image_path: Path to hand X-ray image.
            sex: 0=female, 1=male, -1=unknown (defaults to 0).
            with_uncertainty: Whether to compute MC Dropout uncertainty.
            with_gradcam: Whether to generate GradCAM heatmap.

        Returns:
            Dict with prediction results.
        """
        image_tensor, sex_tensor = self._preprocess(image_path, sex)

        with torch.no_grad():
            outputs = self.model(image_tensor, sex_tensor)
            age_z = outputs["age"].item()
            age_months = age_z * AGE_STD + AGE_MEAN

        result = {
            "predicted_age_months": float(age_months),
            "predicted_age_years": float(age_months / 12),
            "sex": "male" if sex == 1 else "female" if sex == 0 else "unknown",
        }

        if "sex_logits" in outputs:
            sex_probs = torch.softmax(outputs["sex_logits"], dim=-1)
            result["predicted_sex_confidence"] = {
                "female": float(sex_probs[0, 0]),
                "male": float(sex_probs[0, 1]),
            }

        if with_uncertainty:
            from boneage.inference.uncertainty import mc_dropout_predict

            unc = mc_dropout_predict(
                self.model,
                image_tensor,
                sex_tensor,
                num_samples=self.cfg.inference.mc_dropout.num_samples,
            )
            result.update(unc)

        if with_gradcam:
            from boneage.explain.gradcam import generate_gradcam

            heatmap = generate_gradcam(
                self.model,
                image_tensor,
                self.cfg.model.backbone,
            )
            result["gradcam_heatmap"] = heatmap

        return result

    def predict_batch(
        self,
        image_paths: list[str | Path],
        sexes: list[int] | None = None,
    ) -> list[dict]:
        """Predict bone age for multiple images."""
        if sexes is None:
            sexes = [-1] * len(image_paths)
        return [
            self.predict(path, sex) for path, sex in zip(image_paths, sexes)
        ]

    def _preprocess(
        self, image_path: str | Path, sex: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Load and preprocess a single image."""
        image = load_image(image_path, self.cfg.model.input_size)
        image_3ch = np.stack([image] * 3, axis=-1)
        transformed = self.transform(image=image_3ch)
        image_tensor = transformed["image"][:1].unsqueeze(0).to(self.device)

        # Default unknown sex to female (convention)
        sex_val = sex if sex >= 0 else 0
        sex_tensor = torch.tensor([sex_val], dtype=torch.long, device=self.device)

        return image_tensor, sex_tensor
