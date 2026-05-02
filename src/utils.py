"""Utility helpers: seeding, logging, plotting."""
from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)


def set_seed(seed: int) -> None:
    """Seed every RNG we touch so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logger(log_path: Path | str, name: str = "pneumonia") -> logging.Logger:
    """Return a logger that writes both to console and to ``log_path``."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    # Avoid duplicate handlers when called multiple times in a notebook.
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")

    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger


def plot_roc_curve(
    y_true: Sequence[int], y_scores: Sequence[float], save_path: Path | str
) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f"ROC (AUC = {roc_auc:.3f})", linewidth=2)
    plt.plot([0, 1], [0, 1], "--", color="grey", label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Pneumonia vs No Pneumonia")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    return roc_auc


def plot_pr_curve(
    y_true: Sequence[int], y_scores: Sequence[float], save_path: Path | str
) -> float:
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    pr_auc = auc(recall, precision)

    plt.figure(figsize=(6, 6))
    plt.plot(recall, precision, label=f"PR (AUC = {pr_auc:.3f})", linewidth=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curve")
    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    return pr_auc


def plot_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    save_path: Path | str,
    class_names: Sequence[str] = ("No Pneumonia", "Pneumonia"),
) -> np.ndarray:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=False,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    return cm


def plot_training_curves(
    history: Mapping[str, Sequence[float]], save_path: Path | str
) -> None:
    """Plot loss, val AUC, and val F1 over epochs."""
    epochs = range(1, len(history["train_loss"]) + 1)
    has_f1 = "val_f1" in history and len(history["val_f1"]) == len(history["train_loss"])

    n = 3 if has_f1 else 2
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    ax1, ax2 = axes[0], axes[1]

    ax1.plot(epochs, history["train_loss"], label="Train", marker="o")
    ax1.plot(epochs, history["val_loss"], label="Val", marker="o")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training / Validation Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["val_auc"], label="Val AUC", marker="o", color="tab:green")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("ROC-AUC")
    ax2.set_title("Validation AUC")
    ax2.set_ylim(0, 1)
    ax2.legend()
    ax2.grid(alpha=0.3)

    if has_f1:
        ax3 = axes[2]
        ax3.plot(epochs, history["val_f1"], label="Val F1*", marker="o", color="tab:red")
        ax3.set_xlabel("Epoch")
        ax3.set_ylabel("F1 (best threshold)")
        ax3.set_title("Validation F1")
        ax3.set_ylim(0, 1)
        ax3.legend()
        ax3.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
