"""Grad-CAM heatmap generation and overlay rendering.

Wraps ``pytorch-grad-cam`` to produce a heatmap for the positive
(pneumonia) logit and blend it with the original PIL image.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget


def generate_gradcam(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    target_layer: torch.nn.Module,
) -> np.ndarray:
    """Return a 2-D float heatmap in [0, 1] for the positive-class logit.

    ``image_tensor`` should already be normalized and have shape
    ``(1, 3, H, W)`` on the same device as the model.
    """
    if image_tensor.dim() == 3:
        image_tensor = image_tensor.unsqueeze(0)

    cam = GradCAM(model=model, target_layers=[target_layer])
    targets = [BinaryClassifierOutputTarget(1)]
    heatmap = cam(input_tensor=image_tensor, targets=targets)
    return heatmap[0]


def overlay_heatmap(
    image_pil: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.4,
) -> Image.Image:
    """Blend a 2-D heatmap (jet) onto a PIL image."""
    img = np.array(image_pil.convert("RGB"))
    h, w = img.shape[:2]

    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8 = np.uint8(255 * np.clip(heatmap_resized, 0, 1))
    color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)

    blended = np.uint8((1 - alpha) * img + alpha * color)
    return Image.fromarray(blended)


def load_and_preprocess(
    image_path: Path | str, image_size: int, mean: Tuple[float, ...], std: Tuple[float, ...]
) -> Tuple[Image.Image, torch.Tensor]:
    """Load an X-ray and return (PIL image at display size, normalized tensor)."""
    from torchvision import transforms

    pil = Image.open(image_path).convert("RGB")
    eval_tf = transforms.Compose([
        transforms.Resize(image_size + 32),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    tensor = eval_tf(pil)
    display = pil.resize((image_size, image_size))
    return display, tensor


if __name__ == "__main__":
    # Self-test: pick any PNG under data/ and run Grad-CAM with a fresh model.
    import glob
    import sys

    import config
    from src.model import build_model, get_target_layer

    matches = glob.glob(str(config.IMAGES_DIR / "*.png"))
    if not matches:
        print("No images under data/images — skipping self-test.")
        sys.exit(0)

    img_path = matches[0]
    pil, tensor = load_and_preprocess(
        img_path, config.IMAGE_SIZE, config.IMAGENET_MEAN, config.IMAGENET_STD
    )
    model = build_model(config.MODEL_NAME).to(config.DEVICE).eval()
    target_layer = get_target_layer(model, config.MODEL_NAME)
    heatmap = generate_gradcam(model, tensor.unsqueeze(0).to(config.DEVICE), target_layer)
    overlay = overlay_heatmap(pil, heatmap)
    out = config.PREDICTIONS_DIR / "gradcam_self_test.png"
    overlay.save(out)
    print(f"Saved self-test overlay to {out}")
