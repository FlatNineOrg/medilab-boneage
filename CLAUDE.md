# CLAUDE.md

## Project overview

BoneAge is a deep learning system for predicting skeletal bone age (in months) from pediatric hand X-ray images. It targets the RSNA Pediatric Bone Age Challenge dataset.

## Tech stack

- **Python 3.10+** with `pyproject.toml` (setuptools backend)
- **PyTorch + PyTorch Lightning** for training
- **timm** for pretrained backbones (ConvNeXt, ViT, EfficientNet)
- **albumentations** for augmentation
- **Pydantic v2** for config validation (YAML configs in `configs/`)
- **Typer + Rich** for CLI
- **FastAPI** for REST API, **Gradio** for demo UI

## Repository layout

- `src/boneage/` -- main package (installed as `boneage`)
- `configs/` -- YAML training configs
- `scripts/` -- standalone training/eval/data-prep scripts
- `notebooks/` -- Jupyter notebooks
- `tests/` -- pytest tests
- `docker/` -- Dockerfile + docker-compose

## Commands

```bash
# Install (editable, all extras)
pip install -e ".[all]"

# Install dev deps
pip install -e ".[dev]"

# Run tests
pytest

# Run single test
pytest tests/test_config.py

# Lint
ruff check src/ tests/ scripts/

# Format
ruff format src/ tests/ scripts/

# Type check
mypy src/boneage/

# Train
python scripts/train.py configs/default.yaml

# CLI
boneage predict hand.png --sex male
boneage train configs/default.yaml
boneage serve
```

## Code conventions

- Ruff for linting and formatting (line length 100, target py310)
- Lint rules: E, F, I, N, W, UP, B, SIM (E501 ignored)
- Type hints throughout; mypy with `ignore_missing_imports`
- Pydantic models for all config; YAML files are validated on load
- PyTorch Lightning module pattern: `BoneAgeModel(pl.LightningModule)`
- Age values are normalized (z-score) internally; predictions are in months
- Sex encoded as int: 0=female, 1=male, -1=unknown

## Architecture notes

- Backbone is swappable via config (`model.backbone`); timm registry in `models/backbone.py`
- Multi-task: primary age regression + optional auxiliary sex classification
- Loss uses learned task weights (`models/losses.py`)
- Differential learning rate: backbone at 0.1x head LR
- Inference supports TTA (rotation + flip), MC Dropout uncertainty, conformal intervals, bias correction
