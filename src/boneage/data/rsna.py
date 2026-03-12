"""RSNA Pediatric Bone Age dataset download and preparation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from rich.console import Console

console = Console()


def prepare_rsna_dataset(
    raw_dir: str | Path,
    output_dir: str | Path,
    train_csv: str | Path | None = None,
) -> Path:
    """Prepare RSNA dataset from Kaggle download into standard format.

    Expected raw_dir layout (from Kaggle):
        raw_dir/
            boneage-training-dataset/
                boneage-training-dataset/
                    *.png
            boneage-test-dataset/
                boneage-test-dataset/
                    *.png
            train.csv (or boneage-training-dataset.csv)

    Args:
        raw_dir: Path to extracted Kaggle download.
        output_dir: Path to output directory.
        train_csv: Override path to training annotations CSV.

    Returns:
        Path to the output annotation CSV.
    """
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir = output_dir / "images"
    image_dir.mkdir(exist_ok=True)

    # Find annotation CSV
    if train_csv:
        ann_df = pd.read_csv(train_csv)
    else:
        ann_df = _find_and_load_annotations(raw_dir)

    # Standardize columns
    ann_df = _standardize_columns(ann_df)

    console.print(f"Found {len(ann_df)} annotations")

    # Symlink images (fast, saves disk space)
    image_source_dirs = _find_image_dirs(raw_dir)
    linked = 0
    for source_dir in image_source_dirs:
        png_files = list(source_dir.glob("*.png"))
        for img_path in png_files:
            dest = image_dir / img_path.name
            if not dest.exists():
                dest.symlink_to(img_path.resolve())
                linked += 1

    console.print(f"Linked {linked} images to {image_dir}")

    # Save standardized annotations
    output_csv = output_dir / "annotation.csv"
    ann_df.to_csv(output_csv, index=False)
    console.print(f"Saved annotations to {output_csv}")

    return output_csv


def _find_and_load_annotations(raw_dir: Path) -> pd.DataFrame:
    """Search for annotations CSV in common locations."""
    candidates = [
        raw_dir / "train.csv",
        raw_dir / "boneage-training-dataset.csv",
        raw_dir / "boneage-training-dataset" / "train.csv",
    ]
    for path in candidates:
        if path.exists():
            return pd.read_csv(path)

    # Try any CSV
    csvs = list(raw_dir.rglob("*.csv"))
    if csvs:
        return pd.read_csv(csvs[0])

    raise FileNotFoundError(f"No annotation CSV found in {raw_dir}")


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names to: id, boneage, male."""
    col_map = {}

    # ID column
    for col in df.columns:
        lower = col.lower()
        if lower in ("id", "image_id", "imageid", "case_id"):
            col_map[col] = "id"
            break

    # Age column
    for col in df.columns:
        lower = col.lower()
        if lower in ("boneage", "bone_age", "age", "bone age (months)"):
            col_map[col] = "boneage"
            break

    # Sex column
    for col in df.columns:
        lower = col.lower()
        if lower in ("male", "sex", "gender"):
            col_map[col] = "male"
            break

    df = df.rename(columns=col_map)

    # Convert sex to binary if needed
    if "male" in df.columns:
        if df["male"].dtype == object or df["male"].dtype == bool:
            df["male"] = df["male"].map(
                {
                    True: 1, False: 0,
                    "True": 1, "False": 0,
                    "true": 1, "false": 0,
                    "male": 1, "Male": 1, "M": 1,
                    "female": 0, "Female": 0, "F": 0,
                }
            ).astype(int)

    return df


def _find_image_dirs(raw_dir: Path) -> list[Path]:
    """Find directories containing PNG images."""
    dirs = []
    for d in raw_dir.rglob("*"):
        if d.is_dir() and any(d.glob("*.png")):
            dirs.append(d)
    return dirs
