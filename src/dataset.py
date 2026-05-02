"""NIH ChestX-ray14 dataset wrapper, splits, and dataloaders.

Notes
-----
- Pneumonia is encoded as binary: 1 if "Pneumonia" appears in
  ``Finding Labels``, 0 otherwise. The dataset is multi-label, but for
  this project we collapse to a binary problem.
- Splits are patient-level via ``GroupShuffleSplit`` on ``Patient ID``
  to prevent leakage. Models that train on one image of a patient and
  test on another have inflated metrics.
- ``data/`` may be a symlink (e.g. into Google Drive). pathlib handles
  this transparently.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

import config

logger = logging.getLogger("pneumonia")


class ChestXrayDataset(Dataset):
    """Binary chest X-ray dataset for pneumonia classification."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: Path | str,
        transform: transforms.Compose | None = None,
    ):
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        img_path = self.image_dir / row["Image Index"]
        # NIH images are grayscale PNGs; ResNet expects 3 channels.
        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = torch.tensor(row["pneumonia"], dtype=torch.float32)
        return image, label


def get_transforms(train: bool) -> transforms.Compose:
    """Build train- or eval-time torchvision transforms."""
    if train:
        return transforms.Compose([
            transforms.Resize(config.RESIZE_SIZE),
            transforms.CenterCrop(config.IMAGE_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(config.RESIZE_SIZE),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])


def _filter_existing_images(df: pd.DataFrame, image_dir: Path) -> pd.DataFrame:
    """Drop CSV rows whose image file isn't on disk.

    The full NIH dataset has 112,120 images. When running a subset on
    Mac, most images won't exist locally — silently filter them.
    """
    available = {p.name for p in image_dir.glob("*.png")}
    if len(available) < 1000:
        logger.warning(
            "Only %d images found under %s. Running in subset/dev mode?",
            len(available),
            image_dir,
        )
    if Path(image_dir).is_symlink():
        logger.info("Using dataset from Drive symlink: %s", image_dir)

    keep = df["Image Index"].isin(available)
    dropped = (~keep).sum()
    if dropped:
        logger.warning("Dropping %d CSV rows with missing image files.", dropped)
    return df[keep].reset_index(drop=True)


def load_and_split_data(
    csv_path: Path | str = config.CSV_PATH,
    image_dir: Path | str = config.IMAGES_DIR,
    seed: int = config.SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load NIH metadata, derive binary labels, and split by Patient ID."""
    csv_path = Path(csv_path)
    image_dir = Path(image_dir)

    df = pd.read_csv(csv_path)
    df["pneumonia"] = df["Finding Labels"].str.contains(
        config.POSITIVE_LABEL, case=False, na=False
    ).astype(int)

    df = _filter_existing_images(df, image_dir)
    if df.empty:
        raise RuntimeError(
            f"No usable rows after filtering. Check {image_dir} contains the expected PNGs."
        )

    groups = df["Patient ID"].values

    # Two-stage GroupShuffleSplit: first hold out (val + test), then split it.
    val_test_size = config.VAL_RATIO + config.TEST_RATIO
    gss1 = GroupShuffleSplit(n_splits=1, test_size=val_test_size, random_state=seed)
    train_idx, val_test_idx = next(gss1.split(df, groups=groups))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_test_df = df.iloc[val_test_idx].reset_index(drop=True)

    test_size_within = config.TEST_RATIO / val_test_size
    gss2 = GroupShuffleSplit(n_splits=1, test_size=test_size_within, random_state=seed)
    val_idx, test_idx = next(
        gss2.split(val_test_df, groups=val_test_df["Patient ID"].values)
    )

    val_df = val_test_df.iloc[val_idx].reset_index(drop=True)
    test_df = val_test_df.iloc[test_idx].reset_index(drop=True)

    # Sanity check: no patient should appear in two splits.
    train_p, val_p, test_p = (
        set(train_df["Patient ID"]),
        set(val_df["Patient ID"]),
        set(test_df["Patient ID"]),
    )
    assert not (train_p & val_p), "Patient leakage between train and val"
    assert not (train_p & test_p), "Patient leakage between train and test"
    assert not (val_p & test_p), "Patient leakage between val and test"

    for name, split in (("Train", train_df), ("Val", val_df), ("Test", test_df)):
        prev = split["pneumonia"].mean() if len(split) else 0.0
        logger.info(
            "%s: %d images, %d patients, %d positive (%.2f%%)",
            name,
            len(split),
            split["Patient ID"].nunique(),
            int(split["pneumonia"].sum()),
            prev * 100,
        )

    return train_df, val_df, test_df


def _make_weighted_sampler(labels: np.ndarray) -> WeightedRandomSampler:
    """Inverse-frequency weighted sampler to balance the rare positive class."""
    class_counts = np.bincount(labels, minlength=2).astype(float)
    class_weights = 1.0 / np.maximum(class_counts, 1.0)
    sample_weights = class_weights[labels]
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


def get_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    image_dir: Path | str = config.IMAGES_DIR,
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
    pin_memory: bool = config.PIN_MEMORY,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_ds = ChestXrayDataset(train_df, image_dir, get_transforms(train=True))
    val_ds = ChestXrayDataset(val_df, image_dir, get_transforms(train=False))
    test_ds = ChestXrayDataset(test_df, image_dir, get_transforms(train=False))

    train_sampler = _make_weighted_sampler(train_df["pneumonia"].to_numpy())

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader


def compute_pos_weight(train_df: pd.DataFrame) -> torch.Tensor:
    """Positive-class weight for ``BCEWithLogitsLoss`` = N_neg / N_pos."""
    n_pos = int(train_df["pneumonia"].sum())
    n_neg = len(train_df) - n_pos
    if n_pos == 0:
        return torch.tensor(1.0)
    return torch.tensor(n_neg / n_pos, dtype=torch.float32)
