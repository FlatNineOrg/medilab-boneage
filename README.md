# BoneAge

Modern open-source bone age assessment from pediatric hand X-rays using deep learning.

Predicts skeletal maturity (in months) from a single hand/wrist radiograph, with uncertainty quantification and explainability. Built on PyTorch Lightning and [timm](https://github.com/huggingface/pytorch-image-models).

## Features

- **Multiple backbones** -- ConvNeXt, ViT, EfficientNet via timm
- **Sex-aware prediction** -- sex embedding input + optional auxiliary sex classification task
- **Uncertainty quantification** -- MC Dropout, test-time augmentation (TTA), conformal prediction intervals
- **Bias correction** -- age-dependent bias correction for improved calibration
- **Explainability** -- GradCAM and attention map visualizations
- **Production-ready** -- FastAPI server, Gradio demo, Docker support, CLI

## Quick start

```bash
# Install
pip install -e ".[all]"

# Predict
boneage predict hand.png --sex male --uncertainty

# Train
boneage train configs/default.yaml

# Evaluate
boneage evaluate configs/default.yaml --checkpoint outputs/checkpoints/best.ckpt

# API server
boneage serve --model outputs/checkpoints/best.ckpt

# Gradio demo
boneage demo --model outputs/checkpoints/best.ckpt
```

## Project structure

```
src/boneage/
  config.py           # Pydantic config models
  cli.py              # Typer CLI (predict, train, evaluate, serve, demo)
  models/
    backbone.py       # timm backbone factory
    heads.py          # Regression + aux sex head
    losses.py         # Multi-task loss with learned weights
    metrics.py        # MAE/RMSE in months
    bone_age_model.py # PyTorch Lightning module
  data/
    preprocessing.py  # Image preprocessing, normalization
    datamodule.py     # Lightning DataModule for RSNA dataset
  inference/
    predictor.py      # High-level prediction API
    tta.py            # Test-time augmentation
    uncertainty.py    # MC Dropout uncertainty
    bias_correction.py
  explain/
    gradcam.py        # GradCAM heatmaps
    attention_maps.py # Attention visualization
    visualization.py  # Plotting utilities
  api/                # FastAPI REST API
  demo/               # Gradio web demo
configs/              # YAML training configs
scripts/              # Standalone training/evaluation/data-prep scripts
notebooks/            # Jupyter notebooks for exploration
docker/               # Dockerfile + docker-compose
```

## Data

Uses the [RSNA Pediatric Bone Age Challenge](https://www.kaggle.com/datasets/kmader/rsna-bone-age) dataset from Kaggle (~10 GB, 12,611 training + 200 validation images).

```bash
# After downloading from Kaggle:
python scripts/prepare_rsna.py --raw-dir /path/to/kaggle/download --output-dir ./data/rsna
```

## Training on Kaggle

See `notebooks/02_training_kaggle.ipynb` for a ready-to-run Kaggle notebook. Setup:

1. Create a new Kaggle notebook
2. Add the **RSNA Bone Age** dataset by kmader
3. Enable GPU (T4) and Internet access
4. `pip install git+https://github.com/mikerubini/boneage.git` in the first cell

## Configuration

All settings are in YAML configs validated by Pydantic. Override any default:

```bash
boneage train configs/default.yaml           # defaults
boneage train configs/convnext_tiny.yaml      # ConvNeXt-Tiny specific
boneage train configs/vit_small.yaml          # ViT-Small specific
```

Key settings: backbone, input size, augmentation, optimizer, scheduler, early stopping, TTA, MC Dropout, conformal prediction. See `configs/default.yaml` for the full reference.

## Docker

```bash
cd docker
docker compose up --build
# API available at http://localhost:8000
```

## License

Apache 2.0
