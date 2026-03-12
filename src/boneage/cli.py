"""Typer CLI for BoneAge."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console

app = typer.Typer(
    name="boneage",
    help="BoneAge: Modern bone age assessment from pediatric hand X-rays.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def predict(
    image: Annotated[Path, typer.Argument(help="Path to hand X-ray image (PNG/JPEG/DICOM)")],
    sex: Annotated[str, typer.Option(help="Patient sex: 'male' or 'female'")] = "unknown",
    model_path: Annotated[
        Optional[Path], typer.Option("--model", help="Path to model checkpoint")
    ] = None,
    config: Annotated[
        Optional[Path], typer.Option("--config", help="Path to config YAML")
    ] = None,
    explain: Annotated[bool, typer.Option("--explain", help="Generate GradCAM heatmap")] = False,
    output: Annotated[
        Optional[Path], typer.Option("--output", "-o", help="Save results to JSON file")
    ] = None,
    uncertainty: Annotated[
        bool, typer.Option("--uncertainty", help="Estimate prediction uncertainty")
    ] = False,
) -> None:
    """Predict bone age from a hand X-ray image."""
    from boneage.config import BoneAgeConfig
    from boneage.inference.predictor import Predictor

    cfg = BoneAgeConfig.from_yaml(config) if config else BoneAgeConfig()
    predictor = Predictor(cfg, model_path=model_path)

    sex_val = _parse_sex(sex)
    result = predictor.predict(
        image_path=image,
        sex=sex_val,
        with_uncertainty=uncertainty,
        with_gradcam=explain,
    )

    _print_result(result)
    if output:
        import json

        output.write_text(json.dumps(result, indent=2, default=str))
        console.print(f"Results saved to {output}")


@app.command()
def train(
    config: Annotated[Path, typer.Argument(help="Path to training config YAML")],
    resume: Annotated[
        Optional[Path], typer.Option("--resume", help="Resume from checkpoint")
    ] = None,
    seed: Annotated[Optional[int], typer.Option("--seed", help="Random seed override")] = None,
) -> None:
    """Train a bone age model."""
    from boneage.config import BoneAgeConfig

    cfg = BoneAgeConfig.from_yaml(config)
    if seed is not None:
        cfg.training.seed = seed

    from boneage.models.bone_age_model import BoneAgeModel
    from boneage.data.datamodule import BoneAgeDataModule

    import pytorch_lightning as pl

    pl.seed_everything(cfg.training.seed, workers=True)

    datamodule = BoneAgeDataModule(cfg)
    model = BoneAgeModel(cfg)

    callbacks = _build_callbacks(cfg)
    trainer = pl.Trainer(
        max_epochs=cfg.training.max_epochs,
        precision=cfg.training.precision,
        accumulate_grad_batches=cfg.training.accumulate_grad_batches,
        gradient_clip_val=cfg.training.gradient_clip_val,
        callbacks=callbacks,
        log_every_n_steps=cfg.logging.log_every_n_steps,
        deterministic=True,
    )

    trainer.fit(model, datamodule=datamodule, ckpt_path=resume)
    console.print("[green]Training complete![/green]")

    if trainer.checkpoint_callback and trainer.checkpoint_callback.best_model_path:
        console.print(f"Best model: {trainer.checkpoint_callback.best_model_path}")


@app.command()
def evaluate(
    config: Annotated[Path, typer.Argument(help="Path to config YAML")],
    checkpoint: Annotated[Path, typer.Option("--checkpoint", "-c", help="Model checkpoint")],
    split: Annotated[str, typer.Option(help="Dataset split: test or val")] = "test",
) -> None:
    """Evaluate a trained model on a dataset split."""
    from boneage.config import BoneAgeConfig
    from boneage.models.bone_age_model import BoneAgeModel
    from boneage.data.datamodule import BoneAgeDataModule

    import pytorch_lightning as pl

    cfg = BoneAgeConfig.from_yaml(config)
    datamodule = BoneAgeDataModule(cfg)
    model = BoneAgeModel.load_from_checkpoint(str(checkpoint), config=cfg)

    trainer = pl.Trainer(precision=cfg.training.precision)
    if split == "test":
        trainer.test(model, datamodule=datamodule)
    else:
        trainer.validate(model, datamodule=datamodule)


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="API host")] = "0.0.0.0",
    port: Annotated[int, typer.Option(help="API port")] = 8000,
    model_path: Annotated[
        Optional[Path], typer.Option("--model", help="Path to model checkpoint")
    ] = None,
    config: Annotated[
        Optional[Path], typer.Option("--config", help="Path to config YAML")
    ] = None,
) -> None:
    """Start the FastAPI prediction server."""
    import uvicorn

    import os

    if model_path:
        os.environ["BONEAGE_MODEL_PATH"] = str(model_path)
    if config:
        os.environ["BONEAGE_CONFIG_PATH"] = str(config)

    console.print(f"Starting BoneAge API at http://{host}:{port}")
    uvicorn.run("boneage.api.app:app", host=host, port=port, reload=False)


@app.command()
def demo(
    model_path: Annotated[
        Optional[Path], typer.Option("--model", help="Path to model checkpoint")
    ] = None,
    share: Annotated[bool, typer.Option("--share", help="Create public Gradio link")] = False,
) -> None:
    """Launch the Gradio web demo."""
    from boneage.demo.gradio_app import create_demo

    demo_app = create_demo(model_path=model_path)
    demo_app.launch(share=share)


def _parse_sex(sex: str) -> int:
    """Parse sex string to integer (0=female, 1=male, -1=unknown)."""
    sex = sex.strip().lower()
    if sex in ("male", "m", "1"):
        return 1
    elif sex in ("female", "f", "0"):
        return 0
    return -1


def _print_result(result: dict) -> None:
    console.print()
    console.print("[bold]Bone Age Prediction[/bold]")
    console.print(f"  Age: [cyan]{result['predicted_age_months']:.1f} months[/cyan]")
    console.print(
        f"  Age: [cyan]{result['predicted_age_months'] / 12:.1f} years[/cyan]"
    )
    if "uncertainty_std" in result:
        console.print(f"  Uncertainty (std): {result['uncertainty_std']:.2f} months")
    if "confidence_interval" in result:
        ci = result["confidence_interval"]
        console.print(f"  90% CI: [{ci[0]:.1f}, {ci[1]:.1f}] months")
    console.print()


def _build_callbacks(cfg) -> list:
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import (
        EarlyStopping,
        LearningRateMonitor,
        ModelCheckpoint,
    )

    return [
        ModelCheckpoint(
            monitor=cfg.logging.monitor,
            mode="min",
            save_top_k=cfg.logging.save_top_k,
            filename="boneage-{epoch:02d}-{val/mae_months:.2f}",
        ),
        EarlyStopping(
            monitor=cfg.training.early_stopping.monitor,
            patience=cfg.training.early_stopping.patience,
            mode=cfg.training.early_stopping.mode,
        ),
        LearningRateMonitor(logging_interval="step"),
    ]
