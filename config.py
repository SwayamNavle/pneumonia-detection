"""Project-wide configuration.

All hyperparameters and paths live here. Values can be overridden via
environment variables.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch


# --- Paths --------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
CSV_PATH = DATA_DIR / "Data_Entry_2017.csv"

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
LOG_PATH = OUTPUTS_DIR / "training.log"

BEST_MODEL_PATH = MODELS_DIR / "best_model.pth"

for _d in (MODELS_DIR, OUTPUTS_DIR, PLOTS_DIR, PREDICTIONS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# --- Device -------------------------------------------------------------
def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE: torch.device = get_device()

# Default backbone: CheXNet's DenseNet-121 on GPU, ResNet-18 on CPU/MPS for speed.
_default_model = "densenet121" if DEVICE.type == "cuda" else "resnet18"
MODEL_NAME: str = os.getenv("MODEL_NAME", _default_model)

BATCH_SIZE: int = int(os.getenv("BATCH_SIZE", 32 if DEVICE.type == "cuda" else 16))
NUM_WORKERS: int = int(os.getenv("NUM_WORKERS", 2))
PIN_MEMORY: bool = DEVICE.type == "cuda"


# --- Data ---------------------------------------------------------------
# 320x320 captures more pathology than 224 on chest X-rays (CheXpert paper).
IMAGE_SIZE: int = int(os.getenv("IMAGE_SIZE", 320 if DEVICE.type == "cuda" else 224))
RESIZE_SIZE: int = int(os.getenv("RESIZE_SIZE", IMAGE_SIZE + 32))

TRAIN_RATIO: float = float(os.getenv("TRAIN_RATIO", 0.70))
VAL_RATIO: float = float(os.getenv("VAL_RATIO", 0.15))
TEST_RATIO: float = float(os.getenv("TEST_RATIO", 0.15))

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --- Training -----------------------------------------------------------
EPOCHS: int = int(os.getenv("EPOCHS", 15))
LEARNING_RATE: float = float(os.getenv("LEARNING_RATE", 1e-4))
WEIGHT_DECAY: float = float(os.getenv("WEIGHT_DECAY", 1e-4))
SEED: int = int(os.getenv("SEED", 42))

WARMUP_EPOCHS: int = int(os.getenv("WARMUP_EPOCHS", 1))

# Focal loss params (Lin et al., 2017). gamma=0 collapses to BCE.
USE_FOCAL_LOSS: bool = os.getenv("USE_FOCAL_LOSS", "1") == "1"
FOCAL_GAMMA: float = float(os.getenv("FOCAL_GAMMA", 2.0))
LABEL_SMOOTHING: float = float(os.getenv("LABEL_SMOOTHING", 0.05))

USE_AMP: bool = os.getenv("USE_AMP", "1") == "1" and DEVICE.type == "cuda"
USE_EMA: bool = os.getenv("USE_EMA", "1") == "1"
EMA_DECAY: float = float(os.getenv("EMA_DECAY", 0.9995))

USE_RANDAUGMENT: bool = os.getenv("USE_RANDAUGMENT", "1") == "1"


# --- Class definitions --------------------------------------------------
CLASS_NAMES = ["No Pneumonia", "Pneumonia"]
POSITIVE_LABEL = "Pneumonia"


# --- Streamlit / inference ---------------------------------------------
DEFAULT_THRESHOLD: float = float(os.getenv("DEFAULT_THRESHOLD", 0.5))
USE_TTA: bool = os.getenv("USE_TTA", "1") == "1"
