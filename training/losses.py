"""
Loss functions — Focal Loss + standard cross-entropy.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import config as C


class FocalLoss(nn.Module):
    """FL(pₜ) = -α (1-pₜ)^γ  log(pₜ)"""

    def __init__(self, gamma=C.FOCAL_GAMMA, alpha=C.FOCAL_ALPHA):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        return (self.alpha * (1 - pt) ** self.gamma * ce).mean()
