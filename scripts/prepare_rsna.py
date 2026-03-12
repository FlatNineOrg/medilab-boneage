#!/usr/bin/env python3
"""Prepare the RSNA Pediatric Bone Age dataset.

Usage:
    python scripts/prepare_rsna.py --raw-dir /path/to/kaggle/download --output-dir ./data/rsna
"""

from __future__ import annotations

import argparse
from pathlib import Path

from boneage.data.rsna import prepare_rsna_dataset


def main():
    parser = argparse.ArgumentParser(description="Prepare RSNA bone age dataset")
    parser.add_argument("--raw-dir", type=Path, required=True, help="Path to raw Kaggle download")
    parser.add_argument("--output-dir", type=Path, default=Path("./data/rsna"), help="Output dir")
    parser.add_argument("--train-csv", type=Path, default=None, help="Override path to train CSV")
    args = parser.parse_args()

    prepare_rsna_dataset(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        train_csv=args.train_csv,
    )
    print("Done!")


if __name__ == "__main__":
    main()
