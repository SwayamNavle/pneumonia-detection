"""Train the pneumonia classifier.

Run examples
------------
    python -m src.train                                # full run, defaults from config
    python -m src.train --subset 2000 --epochs 2      # quick Mac smoke test
    python -m src.train --model resnet18 --batch-size 16
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

import config
from src.dataset import compute_pos_weight, get_dataloaders, load_and_split_data
from src.model import build_model
from src.utils import plot_training_curves, set_seed, setup_logger


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the pneumonia classifier.")
    p.add_argument("--subset", type=int, default=None,
                   help="Limit dataset to N samples for fast iteration on Mac.")
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    p.add_argument("--model", type=str, default=config.MODEL_NAME,
                   help="Backbone name: resnet50 | resnet18 | mobilenet_v3_small")
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Path to checkpoint for resuming training.")
    return p.parse_args()


def _subset_by_patient(df, n: int):
    """Trim a split to roughly N rows while keeping patient-level integrity."""
    if n is None or len(df) <= n:
        return df
    patients = df["Patient ID"].drop_duplicates().tolist()
    kept = []
    total = 0
    for pid in patients:
        chunk = df[df["Patient ID"] == pid]
        kept.append(chunk)
        total += len(chunk)
        if total >= n:
            break
    import pandas as pd
    return pd.concat(kept, ignore_index=True)


def _run_epoch(
    model: nn.Module,
    loader,
    criterion,
    optimizer,
    device,
    train: bool,
    logger,
    epoch_idx: int,
):
    model.train() if train else model.eval()
    losses: List[float] = []
    all_scores: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    desc = f"Epoch {epoch_idx} [{'train' if train else 'val'}]"
    grad_ctx = torch.enable_grad() if train else torch.no_grad()
    with grad_ctx:
        for images, labels in tqdm(loader, desc=desc, leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(images).squeeze(1)
            loss = criterion(logits, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            losses.append(loss.item())
            all_scores.append(torch.sigmoid(logits).detach().cpu().numpy())
            all_labels.append(labels.detach().cpu().numpy())

    y_scores = np.concatenate(all_scores)
    y_true = np.concatenate(all_labels).astype(int)

    # AUC needs both classes present.
    try:
        auc_val = roc_auc_score(y_true, y_scores) if len(np.unique(y_true)) > 1 else float("nan")
    except ValueError:
        auc_val = float("nan")

    mean_loss = float(np.mean(losses)) if losses else float("nan")
    logger.info(
        "%s | loss=%.4f | AUC=%.4f", desc, mean_loss, auc_val,
    )
    return mean_loss, auc_val


def main() -> None:
    args = parse_args()
    set_seed(config.SEED)
    logger = setup_logger(config.LOG_PATH)

    device = config.DEVICE
    logger.info("=" * 60)
    logger.info("Device: %s | Model: %s | Batch size: %d", device, args.model, args.batch_size)

    # --- Data --------------------------------------------------------
    train_df, val_df, test_df = load_and_split_data()
    if args.subset is not None:
        logger.info("--subset %d active: trimming splits for fast iteration.", args.subset)
        # Trim each split proportionally so val/test still exist.
        train_df = _subset_by_patient(train_df, args.subset)
        val_df = _subset_by_patient(val_df, max(args.subset // 5, 32))
        test_df = _subset_by_patient(test_df, max(args.subset // 5, 32))
        logger.info("Subset sizes: train=%d val=%d test=%d", len(train_df), len(val_df), len(test_df))

    train_loader, val_loader, _ = get_dataloaders(
        train_df, val_df, test_df, batch_size=args.batch_size,
    )

    # --- Model -------------------------------------------------------
    model = build_model(args.model).to(device)
    pos_weight = compute_pos_weight(train_df).to(device)
    logger.info("pos_weight (N_neg / N_pos) = %.2f", pos_weight.item())
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=config.LR_SCHEDULER_FACTOR,
        patience=config.LR_SCHEDULER_PATIENCE,
    )

    start_epoch = 1
    best_auc = -1.0
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_auc = ckpt.get("val_auc", -1.0)
        logger.info("Resumed from %s at epoch %d (best AUC %.4f)",
                    args.checkpoint, start_epoch, best_auc)

    # --- Train loop --------------------------------------------------
    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_auc": []}
    for epoch in range(start_epoch, start_epoch + args.epochs):
        train_loss, _ = _run_epoch(
            model, train_loader, criterion, optimizer, device, True, logger, epoch
        )
        val_loss, val_auc = _run_epoch(
            model, val_loader, criterion, optimizer, device, False, logger, epoch
        )
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)

        if not np.isnan(val_auc):
            scheduler.step(val_auc)

        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_auc": float(val_auc),
                    "model_name": args.model,
                    "class_names": config.CLASS_NAMES,
                },
                config.BEST_MODEL_PATH,
            )
            logger.info("Saved new best model (val AUC=%.4f) to %s",
                        val_auc, config.BEST_MODEL_PATH)

    # --- Plots -------------------------------------------------------
    curves_path = config.PLOTS_DIR / "training_curves.png"
    plot_training_curves(history, curves_path)
    logger.info("Saved training curves to %s", curves_path)
    logger.info("Best val AUC: %.4f", best_auc)


if __name__ == "__main__":
    main()
