"""Evaluate the best checkpoint on the held-out test set.

Improvements vs. baseline:
    - Test-Time Augmentation (horizontal flip) — ~0.3-0.7% AUC bump
    - Optimal threshold tuned on validation set, not fixed 0.5
    - Reports AUC, F1, Precision, Recall, Accuracy, Specificity, MCC

Outputs:
    outputs/plots/roc.png
    outputs/plots/pr.png
    outputs/plots/confusion_matrix.png
    outputs/classification_report.txt
    outputs/metrics.json
    outputs/predictions/gradcam_*.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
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
    p.add_argument("--threshold", type=float, default=None,
                   help="Decision threshold. If omitted, tuned on val set for max F1.")
    p.add_argument("--num-gradcam", type=int, default=12)
    p.add_argument("--no-tta", action="store_true")
    return p.parse_args()


def _predict_with_tta(model, images, use_tta: bool) -> torch.Tensor:
    """Mean of probabilities over original + horizontal-flip augmented views."""
    logits = model(images).squeeze(1)
    probs = torch.sigmoid(logits)
    if not use_tta:
        return probs
    flipped = torch.flip(images, dims=[3])
    logits_f = model(flipped).squeeze(1)
    probs_f = torch.sigmoid(logits_f)
    return (probs + probs_f) / 2.0


def _collect_predictions(model, loader, device, use_tta: bool) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    scores: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    with torch.no_grad():
        for images, ys in tqdm(loader, desc=("Test (TTA)" if use_tta else "Test"), leave=False):
            images = images.to(device, non_blocking=True)
            probs = _predict_with_tta(model, images, use_tta)
            scores.append(probs.cpu().numpy())
            labels.append(ys.numpy())
    return np.concatenate(scores), np.concatenate(labels).astype(int)


def _best_f1_threshold(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    f1s = (2 * precision * recall) / np.maximum(precision + recall, 1e-12)
    f1s = f1s[:-1]
    if len(f1s) == 0:
        return 0.5
    return float(thresholds[int(np.argmax(f1s))])


def _save_sample_gradcams(model, target_layer, test_df, device, n, threshold) -> None:
    pos = test_df[test_df["pneumonia"] == 1].head(n // 2)
    neg = test_df[test_df["pneumonia"] == 0].head(n - len(pos))
    sample = pd.concat([pos, neg], ignore_index=True)

    eval_tf = get_transforms(train=False)
    display_tf = transforms.Compose([
        transforms.Resize(config.RESIZE_SIZE),
        transforms.CenterCrop(config.IMAGE_SIZE),
    ])

    from src.dataset import _index_image_dir
    index = _index_image_dir(str(config.IMAGES_DIR))

    for i, row in sample.iterrows():
        name = row["Image Index"]
        img_path = index.get(name) or (config.IMAGES_DIR / name)
        if not Path(img_path).exists():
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
    use_tta = config.USE_TTA and not args.no_tta

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}. Train first with `python -m src.train`."
        )
    ckpt = torch.load(ckpt_path, map_location=device)
    model_name = ckpt.get("model_name", config.MODEL_NAME)
    logger.info("Loading checkpoint %s (model=%s, val AUC=%.4f, val F1*=%.4f)",
                ckpt_path, model_name,
                ckpt.get("val_auc", float("nan")),
                ckpt.get("val_f1", float("nan")))

    model = build_model(model_name).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    train_df, val_df, test_df = load_and_split_data()
    _, val_loader, test_loader = get_dataloaders(train_df, val_df, test_df)

    # Decide threshold: explicit > val-tuned > checkpoint-saved > 0.5
    if args.threshold is not None:
        threshold = args.threshold
        logger.info("Using user-specified threshold = %.3f", threshold)
    else:
        logger.info("Tuning decision threshold on validation set...")
        v_scores, v_true = _collect_predictions(model, val_loader, device, use_tta)
        threshold = _best_f1_threshold(v_true, v_scores)
        logger.info("Best F1 threshold on val = %.3f", threshold)

    y_scores, y_true = _collect_predictions(model, test_loader, device, use_tta)
    y_pred = (y_scores >= threshold).astype(int)

    auc_val = roc_auc_score(y_true, y_scores) if len(np.unique(y_true)) > 1 else float("nan")
    f1 = f1_score(y_true, y_pred, zero_division=0)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred) if len(np.unique(y_pred)) > 1 else float("nan")

    cm = confusion_matrix(y_true, y_pred)
    tn = cm[0, 0] if cm.shape == (2, 2) else 0
    fp = cm[0, 1] if cm.shape == (2, 2) else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")

    plot_roc_curve(y_true, y_scores, config.PLOTS_DIR / "roc.png")
    plot_pr_curve(y_true, y_scores, config.PLOTS_DIR / "pr.png")
    plot_confusion_matrix(
        y_true, y_pred, config.PLOTS_DIR / "confusion_matrix.png", config.CLASS_NAMES
    )

    report_text = classification_report(
        y_true, y_pred, target_names=config.CLASS_NAMES, zero_division=0, digits=4
    )
    report_path = config.OUTPUTS_DIR / "classification_report.txt"
    report_path.write_text(report_text)
    logger.info("Wrote classification report to %s", report_path)

    metrics = {
        "model": model_name,
        "threshold": float(threshold),
        "tta": bool(use_tta),
        "auc": float(auc_val),
        "f1": float(f1),
        "precision": float(prec),
        "recall_sensitivity": float(rec),
        "specificity": float(specificity),
        "accuracy": float(acc),
        "mcc": float(mcc),
        "n_test": int(len(y_true)),
        "n_pos": int(y_true.sum()),
    }
    (config.OUTPUTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    logger.info("=" * 60)
    logger.info("Test results @ threshold %.3f (TTA=%s)", threshold, use_tta)
    logger.info(
        "AUC=%.4f  F1=%.4f  Prec=%.4f  Recall=%.4f  Spec=%.4f  Acc=%.4f  MCC=%.4f",
        auc_val, f1, prec, rec, specificity, acc, mcc,
    )
    print("\n" + report_text)

    target_layer = get_target_layer(model, model_name)
    _save_sample_gradcams(model, target_layer, test_df, device, args.num_gradcam, threshold)
    logger.info("Saved %d Grad-CAM samples to %s", args.num_gradcam, config.PREDICTIONS_DIR)


if __name__ == "__main__":
    main()
