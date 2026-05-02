"""Evaluate the best checkpoint on the held-out test set.

Outputs:
    outputs/plots/roc.png
    outputs/plots/pr.png
    outputs/plots/confusion_matrix.png
    outputs/classification_report.txt
    outputs/predictions/gradcam_*.png   (12 sample overlays)
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torchvision import transforms
from tqdm import tqdm

import config
from src.dataset import get_dataloaders, get_transforms, load_and_split_data
from src.gradcam import generate_gradcam, overlay_heatmap
from src.model import build_model, get_target_layer
from src.utils import (
    plot_confusion_matrix,
    plot_pr_curve,
    plot_roc_curve,
    set_seed,
    setup_logger,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate the pneumonia classifier.")
    p.add_argument("--checkpoint", type=str, default=str(config.BEST_MODEL_PATH))
    p.add_argument("--threshold", type=float, default=config.DEFAULT_THRESHOLD)
    p.add_argument("--num-gradcam", type=int, default=12,
                   help="Number of test-set Grad-CAM overlays to save.")
    return p.parse_args()


def _collect_predictions(model, loader, device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    scores: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    with torch.no_grad():
        for images, ys in tqdm(loader, desc="Test", leave=False):
            images = images.to(device, non_blocking=True)
            logits = model(images).squeeze(1)
            scores.append(torch.sigmoid(logits).cpu().numpy())
            labels.append(ys.numpy())
    return np.concatenate(scores), np.concatenate(labels).astype(int)


def _save_sample_gradcams(
    model, target_layer, test_df: pd.DataFrame, device, n: int, threshold: float
) -> None:
    """Save Grad-CAM overlays for a balanced sample of test images."""
    pos = test_df[test_df["pneumonia"] == 1].head(n // 2)
    neg = test_df[test_df["pneumonia"] == 0].head(n - len(pos))
    sample = pd.concat([pos, neg], ignore_index=True)

    eval_tf = get_transforms(train=False)
    display_tf = transforms.Compose([
        transforms.Resize(config.RESIZE_SIZE),
        transforms.CenterCrop(config.IMAGE_SIZE),
    ])

    for i, row in sample.iterrows():
        img_path = config.IMAGES_DIR / row["Image Index"]
        if not img_path.exists():
            continue
        pil = Image.open(img_path).convert("RGB")
        tensor = eval_tf(pil).unsqueeze(0).to(device)

        with torch.no_grad():
            prob = torch.sigmoid(model(tensor).squeeze(1)).item()
        pred = int(prob >= threshold)

        heatmap = generate_gradcam(model, tensor, target_layer)
        overlay = overlay_heatmap(display_tf(pil), heatmap)

        true_lbl = config.CLASS_NAMES[int(row["pneumonia"])]
        pred_lbl = config.CLASS_NAMES[pred]
        out = config.PREDICTIONS_DIR / (
            f"gradcam_{i:02d}_true-{true_lbl}_pred-{pred_lbl}_p{prob:.2f}.png"
        )
        overlay.save(out)


def main() -> None:
    args = parse_args()
    set_seed(config.SEED)
    logger = setup_logger(config.LOG_PATH)
    device = config.DEVICE

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}. Train first with `python -m src.train`."
        )
    ckpt = torch.load(ckpt_path, map_location=device)
    model_name = ckpt.get("model_name", config.MODEL_NAME)
    logger.info("Loading checkpoint %s (model=%s, val AUC=%.4f)",
                ckpt_path, model_name, ckpt.get("val_auc", float("nan")))

    model = build_model(model_name).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    train_df, val_df, test_df = load_and_split_data()
    _, _, test_loader = get_dataloaders(train_df, val_df, test_df)

    y_scores, y_true = _collect_predictions(model, test_loader, device)
    y_pred = (y_scores >= args.threshold).astype(int)

    auc_val = roc_auc_score(y_true, y_scores) if len(np.unique(y_true)) > 1 else float("nan")
    f1 = f1_score(y_true, y_pred, zero_division=0)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    acc = accuracy_score(y_true, y_pred)

    plot_roc_curve(y_true, y_scores, config.PLOTS_DIR / "roc.png")
    plot_pr_curve(y_true, y_scores, config.PLOTS_DIR / "pr.png")
    plot_confusion_matrix(
        y_true, y_pred, config.PLOTS_DIR / "confusion_matrix.png", config.CLASS_NAMES
    )

    report_text = classification_report(
        y_true, y_pred, target_names=config.CLASS_NAMES, zero_division=0
    )
    report_path = config.OUTPUTS_DIR / "classification_report.txt"
    report_path.write_text(report_text)
    logger.info("Wrote classification report to %s", report_path)

    logger.info("=" * 60)
    logger.info("Test results @ threshold %.2f", args.threshold)
    logger.info("AUC=%.4f  F1=%.4f  Precision=%.4f  Recall=%.4f  Acc=%.4f",
                auc_val, f1, prec, rec, acc)
    print("\n" + report_text)

    target_layer = get_target_layer(model, model_name)
    _save_sample_gradcams(model, target_layer, test_df, device, args.num_gradcam, args.threshold)
    logger.info("Saved %d Grad-CAM samples to %s", args.num_gradcam, config.PREDICTIONS_DIR)


if __name__ == "__main__":
    main()
