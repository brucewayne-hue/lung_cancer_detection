"""
Soft-voting ensemble — average softmax probabilities from N models.
"""

import torch
import torch.nn as nn
from typing import List


class SoftVotingEnsemble(nn.Module):
    """
    Average the softmax outputs of several trained models.

    Usage:
        ensemble = SoftVotingEnsemble([resnet, effnet])
        probs = ensemble(images)          # (B, num_classes)
        preds = probs.argmax(dim=1)
    """

    def __init__(self, models: List[nn.Module]):
        super().__init__()
        self.models = nn.ModuleList(models)

    @torch.no_grad()
    def forward(self, x):
        self.eval()
        probs = torch.stack(
            [torch.softmax(m(x), dim=1) for m in self.models]
        )                               # (n_models, B, C)
        return probs.mean(dim=0)        # (B, C)

    def predict(self, x):
        return self.forward(x).argmax(dim=1)

    def get_name(self):
        names = [m.get_name() for m in self.models if hasattr(m, "get_name")]
        return "Ensemble(" + "+".join(names) + ")"
