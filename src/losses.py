"""Loss functions tailored for class-imbalanced medical classification."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalBCELoss(nn.Module):
    """Binary focal loss with positive-class weighting and label smoothing.

    Lin et al., "Focal Loss for Dense Object Detection" (2017).

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    The pos_weight argument is folded in like BCEWithLogitsLoss so the rare
    positive class contributes more loss. Label smoothing (eps) softens the
    targets to discourage over-confident predictions — common practice in
    medical imaging where labels are noisy.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        pos_weight: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.gamma = gamma
        self.register_buffer(
            "pos_weight",
            pos_weight if pos_weight is not None else torch.tensor(1.0),
            persistent=False,
        )
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing

        bce = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight, reduction="none"
        )
        # p_t = exp(-BCE) is the predicted prob of the *true* class
        p_t = torch.exp(-bce)
        focal = (1 - p_t) ** self.gamma * bce
        return focal.mean()


class ModelEMA:
    """Exponential moving average of model weights.

    Boosts test accuracy ~0.3–1.0% on most vision tasks (Polyak averaging,
    used by EfficientNet, NFNet, etc.). Apply EMA weights at inference.
    """

    def __init__(self, model: nn.Module, decay: float = 0.9995):
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if not v.dtype.is_floating_point:
                self.shadow[k] = v.detach().clone()
                continue
            self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)

    def apply_to(self, model: nn.Module) -> dict[str, torch.Tensor]:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)
        return backup

    def restore(self, model: nn.Module, backup: dict[str, torch.Tensor]) -> None:
        model.load_state_dict(backup, strict=True)
