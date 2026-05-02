"""Model construction and Grad-CAM target-layer selection.

Backbones supported:
    densenet121          — CheXNet (Rajpurkar et al., 2017). Strongest baseline.
    resnet50, resnet18   — torchvision baselines.
    mobilenet_v3_small   — for low-compute deployment.
"""
from __future__ import annotations

import torch.nn as nn
from torchvision import models


SUPPORTED_BACKBONES = (
    "densenet121",
    "resnet50",
    "resnet18",
    "mobilenet_v3_small",
)


def _freeze_resnet_lower(model: nn.Module) -> None:
    trainable = ("layer3", "layer4", "fc")
    for name, param in model.named_parameters():
        param.requires_grad = any(name.startswith(t) for t in trainable)


def _freeze_densenet_lower(model: nn.Module) -> None:
    """Freeze early DenseBlocks; train denseblock3, denseblock4, norm5, classifier."""
    trainable_substrings = ("denseblock3", "denseblock4", "norm5", "classifier")
    for name, param in model.named_parameters():
        param.requires_grad = any(t in name for t in trainable_substrings)


def _freeze_mobilenet_lower(model: nn.Module) -> None:
    n_features = len(model.features)
    last_features_to_train = max(0, n_features - 3)
    for i, block in enumerate(model.features):
        for p in block.parameters():
            p.requires_grad = i >= last_features_to_train
    for p in model.classifier.parameters():
        p.requires_grad = True


def build_model(name: str = "densenet121") -> nn.Module:
    """Return a binary-output model with ImageNet pretraining and partial freezing."""
    name = name.lower()
    if name == "densenet121":
        model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        _freeze_densenet_lower(model)
        in_f = model.classifier.in_features
        model.classifier = nn.Linear(in_f, 1)
    elif name == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        _freeze_resnet_lower(model)
        in_f = model.fc.in_features
        model.fc = nn.Linear(in_f, 1)
    elif name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        _freeze_resnet_lower(model)
        in_f = model.fc.in_features
        model.fc = nn.Linear(in_f, 1)
    elif name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
        )
        _freeze_mobilenet_lower(model)
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, 1)
    else:
        raise ValueError(
            f"Unknown backbone '{name}'. Supported: {SUPPORTED_BACKBONES}"
        )
    return model


def get_target_layer(model: nn.Module, name: str) -> nn.Module:
    """Return the conv layer to use as the Grad-CAM target."""
    name = name.lower()
    if name == "densenet121":
        return model.features.norm5
    if name in ("resnet50", "resnet18"):
        return model.layer4[-1]
    if name == "mobilenet_v3_small":
        return model.features[-1]
    raise ValueError(f"Unknown backbone '{name}'.")
