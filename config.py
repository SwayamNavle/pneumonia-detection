"""Project-wide configuration.

All hyperparameters and paths live here. Values can be overridden via
environment variables, which makes it easy to switch behavior between
local Mac development and Colab training without code edits.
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

# Default backbone: small on Mac/CPU, large on CUDA.
_default_model = "resnet50" if DEVICE.type == "cuda" else "resnet18"
MODEL_NAME: str = os.getenv("MODEL_NAME", _default_model)

BATCH_SIZE: int = int(os.getenv("BATCH_SIZE", 32 if DEVICE.type == "cuda" else 16))
NUM_WORKERS: int = int(os.getenv("NUM_WORKERS", 2))
PIN_MEMORY: bool = DEVICE.type == "cuda"


# --- Data ---------------------------------------------------------------
IMAGE_SIZE: int = int(os.getenv("IMAGE_SIZE", 224))
RESIZE_SIZE: int = int(os.getenv("RESIZE_SIZE", 256))

# Patient-level split ratios. Train + val + test must sum to 1.0.
TRAIN_RATIO: float = float(os.getenv("TRAIN_RATIO", 0.70))
VAL_RATIO: float = float(os.getenv("VAL_RATIO", 0.15))
TEST_RATIO: float = float(os.getenv("TEST_RATIO", 0.15))

# ImageNet stats — used because we transfer-learn from ImageNet weights.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --- Training -----------------------------------------------------------
EPOCHS: int = int(os.getenv("EPOCHS", 10))
LEARNING_RATE: float = float(os.getenv("LEARNING_RATE", 1e-4))
WEIGHT_DECAY: float = float(os.getenv("WEIGHT_DECAY", 1e-5))
SEED: int = int(os.getenv("SEED", 42))

LR_SCHEDULER_PATIENCE: int = int(os.getenv("LR_SCHEDULER_PATIENCE", 2))
LR_SCHEDULER_FACTOR: float = float(os.getenv("LR_SCHEDULER_FACTOR", 0.5))


# --- Class definitions --------------------------------------------------
CLASS_NAMES = ["No Pneumonia", "Pneumonia"]
POSITIVE_LABEL = "Pneumonia"


# --- Streamlit ----------------------------------------------------------
DEFAULT_THRESHOLD: float = float(os.getenv("DEFAULT_THRESHOLD", 0.5))
