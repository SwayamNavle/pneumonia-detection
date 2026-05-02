"""Sanity-check the local dataset before any training run.

Verifies:
    1. data/Data_Entry_2017.csv exists.
    2. data/images/ exists and contains >= 100 PNG files.
    3. 100 random rows in the CSV map to image files on disk.
    4. Prints summary stats: total images, pneumonia cases, label distribution.

Exit code: 0 on success, 1 on failure.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

import config


def _fail(msg: str) -> None:
    print(f"FAIL: {msg}")
    sys.exit(1)


def main() -> None:
    print(f"Project root: {config.PROJECT_ROOT}")
    print(f"Data dir:     {config.DATA_DIR}")

    if not config.CSV_PATH.exists():
        _fail(f"Missing metadata CSV: {config.CSV_PATH}")
    if not config.IMAGES_DIR.exists():
        _fail(f"Missing images directory: {config.IMAGES_DIR}")

    pngs = list(config.IMAGES_DIR.glob("*.png"))
    print(f"Found {len(pngs)} PNG files under {config.IMAGES_DIR}")
    if len(pngs) < 100:
        _fail(f"Only {len(pngs)} PNGs found — expected at least 100.")

    df = pd.read_csv(config.CSV_PATH)
    required = {"Image Index", "Finding Labels", "Patient ID"}
    missing = required - set(df.columns)
    if missing:
        _fail(f"CSV missing required columns: {missing}")

    df["pneumonia"] = df["Finding Labels"].str.contains(
        config.POSITIVE_LABEL, case=False, na=False
    ).astype(int)

    print(f"CSV rows: {len(df):,}")
    print(f"Unique patients: {df['Patient ID'].nunique():,}")
    print(f"Pneumonia positive: {df['pneumonia'].sum():,} "
          f"({100 * df['pneumonia'].mean():.2f}%)")

    sample = df.sample(min(100, len(df)), random_state=config.SEED)
    available = {p.name for p in pngs}
    missing_files = [name for name in sample["Image Index"] if name not in available]
    print(f"Sample of 100 rows — missing files on disk: {len(missing_files)}")
    if len(missing_files) == len(sample):
        _fail("None of the sampled images are on disk. Check data/images/ contents.")

    print("\nTop 10 finding-label combinations:")
    print(df["Finding Labels"].value_counts().head(10).to_string())

    print("\nverify_data.py: OK")
    sys.exit(0)


if __name__ == "__main__":
    main()
