"""Train the pneumonia classifier.

Pipeline (research-paper based):
    - DenseNet-121 backbone (CheXNet, Rajpurkar et al., 2017)
    - Focal Loss + label smoothing (Lin et al., 2017)
    - AdamW + cosine LR schedule with warmup
    - Mixed-precision (AMP) on CUDA
    - Exponential Moving Average of weights (Polyak averaging)
    - Strong augmentation (RandAugment) + RandomErasing

Run examples
------------
    python -m src.train                                # full run, defaults from config
    python -m src.train --subset 2000 --epochs 2      # quick smoke test
    python -m src.train --model densenet121 --epochs 15
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

import config
from src.dataset import compute_pos_weight, get_dataloaders, load_and_split_data
from src.losses import FocalBCELoss, ModelEMA
from src.model import build_model
from src.utils import plot_training_curves, set_seed, setup_logger


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the pneumonia classifier.")
    p.add_argument("--subset", type=int, default=None)
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    p.add_argument("--model", type=str, default=config.MODEL_NAME,
                   help="densenet121 | resnet50 | resnet18 | mobilenet_v3_small")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--no-focal", action="store_true")
    return p.parse_args()


def _subset_by_patient(df, n: int):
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


def _cosine_schedule_with_warmup(optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return LambdaLR(optimizer, lr_lambda)


def _best_f1_threshold(y_true: np.ndarray, y_scores: np.ndarray) -> tuple[float, float]:
    """Return (threshold, best_f1) by sweeping the PR curve."""
    if len(np.unique(y_true)) < 2:
        return 0.5, 0.0
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    f1s = (2 * precision * recall) / np.maximum(precision + recall, 1e-12)
    # precision_recall_curve returns len(thresholds) = len(precision) - 1
    f1s = f1s[:-1]
    if len(f1s) == 0:
        return 0.5, 0.0
    idx = int(np.argmax(f1s))
    return float(thresholds[idx]), float(f1s[idx])


def _run_epoch(
    model, loader, criterion, optimizer, scheduler, scaler, ema, device, train, logger, epoch_idx,
):
    model.train() if train else model.eval()
    losses: List[float] = []
    all_scores: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    desc = f"Epoch {epoch_idx} [{'train' if train else 'val'}]"
    grad_ctx = torch.enable_grad() if train else torch.no_grad()
    use_amp = scaler is not None

    with grad_ctx:
        for images, labels in tqdm(loader, desc=desc, leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if train:
                optimizer.zero_grad(set_to_none=True)

            if use_amp and train:
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(images).squeeze(1)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(images).squeeze(1)
                loss = criterion(logits, labels)
                if train:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

            if train:
                if scheduler is not None:
                    scheduler.step()
                if ema is not None:
                    ema.update(model)

            losses.append(loss.item())
            all_scores.append(torch.sigmoid(logits).detach().float().cpu().numpy())
            all_labels.append(labels.detach().cpu().numpy())

    y_scores = np.concatenate(all_scores)
    y_true = np.concatenate(all_labels).astype(int)

    try:
        auc_val = roc_auc_score(y_true, y_scores) if len(np.unique(y_true)) > 1 else float("nan")
    except ValueError:
        auc_val = float("nan")

    mean_loss = float(np.mean(losses)) if losses else float("nan")

    extra = ""
    f1_at_best = float("nan")
    best_thr = 0.5
    if not train:
        best_thr, f1_at_best = _best_f1_threshold(y_true, y_scores)
        y_pred = (y_scores >= best_thr).astype(int)
        f1_05 = f1_score(y_true, (y_scores >= 0.5).astype(int), zero_division=0)
        extra = f" | F1*={f1_at_best:.4f} (thr={best_thr:.2f}) | F1@0.5={f1_05:.4f}"

    logger.info("%s | loss=%.4f | AUC=%.4f%s", desc, mean_loss, auc_val, extra)
    return mean_loss, auc_val, f1_at_best, best_thr


def main() -> None:
    args = parse_args()
    set_seed(config.SEED)
    logger = setup_logger(config.LOG_PATH)

    device = config.DEVICE
    use_amp = config.USE_AMP and not args.no_amp and device.type == "cuda"
    use_ema = config.USE_EMA and not args.no_ema
    use_focal = config.USE_FOCAL_LOSS and not args.no_focal

    logger.info("=" * 60)
    logger.info(
        "Device: %s | Model: %s | Batch: %d | LR: %.1e | AMP: %s | EMA: %s | Focal: %s",
        device, args.model, args.batch_size, args.lr, use_amp, use_ema, use_focal,
    )

    # --- Data --------------------------------------------------------
    train_df, val_df, test_df = load_and_split_data()
    if args.subset is not None:
        logger.info("--subset %d active.", args.subset)
        train_df = _subset_by_patient(train_df, args.subset)
        val_df = _subset_by_patient(val_df, max(args.subset // 5, 32))
        test_df = _subset_by_patient(test_df, max(args.subset // 5, 32))
        logger.info("Subset sizes: train=%d val=%d test=%d",
                    len(train_df), len(val_df), len(test_df))

    train_loader, val_loader, _ = get_dataloaders(
        train_df, val_df, test_df, batch_size=args.batch_size,
    )

    # --- Model -------------------------------------------------------
    model = build_model(args.model).to(device)
    pos_weight = compute_pos_weight(train_df).to(device)
    logger.info("pos_weight (N_neg / N_pos) = %.2f", pos_weight.item())

    if use_focal:
        criterion = FocalBCELoss(
            gamma=config.FOCAL_GAMMA,
            pos_weight=pos_weight,
            label_smoothing=config.LABEL_SMOOTHING,
        ).to(device)
    else:
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=config.WEIGHT_DECAY,
    )

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch * config.WARMUP_EPOCHS
    scheduler = _cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    ema = ModelEMA(model, decay=config.EMA_DECAY) if use_ema else None

    start_epoch = 1
    best_auc = -1.0
    best_meta = {}
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_auc = ckpt.get("val_auc", -1.0)
        logger.info("Resumed from %s at epoch %d (best AUC %.4f)",
                    args.checkpoint, start_epoch, best_auc)

    # --- Train loop --------------------------------------------------
    history: Dict[str, List[float]] = {
        "train_loss": [], "val_loss": [], "val_auc": [], "val_f1": [],
    }
    for epoch in range(start_epoch, start_epoch + args.epochs):
        train_loss, _, _, _ = _run_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler, ema,
            device, True, logger, epoch,
        )

        # Evaluate with EMA weights if available
        if ema is not None:
            backup = ema.apply_to(model)
        try:
            val_loss, val_auc, val_f1, val_thr = _run_epoch(
                model, val_loader, criterion, None, None, None, None,
                device, False, logger, epoch,
            )
        finally:
            if ema is not None:
                ema.restore(model, backup)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)
        history["val_f1"].append(val_f1)

        if val_auc > best_auc:
            best_auc = val_auc
            # Save the EMA-applied weights as the best checkpoint
            if ema is not None:
                state = ema.shadow
            else:
                state = model.state_dict()
            torch.save(
                {
                    "model_state_dict": state,
                    "epoch": epoch,
                    "val_auc": float(val_auc),
                    "val_f1": float(val_f1),
                    "val_threshold": float(val_thr),
                    "model_name": args.model,
                    "class_names": config.CLASS_NAMES,
                },
                config.BEST_MODEL_PATH,
            )
            best_meta = {"auc": val_auc, "f1": val_f1, "thr": val_thr}
            logger.info("Saved new best (AUC=%.4f, F1*=%.4f, thr=%.2f) -> %s",
                        val_auc, val_f1, val_thr, config.BEST_MODEL_PATH)

    curves_path = config.PLOTS_DIR / "training_curves.png"
    plot_training_curves(history, curves_path)
    logger.info("Saved training curves to %s", curves_path)
    logger.info("Best val AUC: %.4f | F1*: %.4f | thr: %.2f",
                best_meta.get("auc", best_auc),
                best_meta.get("f1", float("nan")),
                best_meta.get("thr", 0.5))


if __name__ == "__main__":
    main()
