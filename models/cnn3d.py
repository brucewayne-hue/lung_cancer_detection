"""
Basic 3D-CNN — 32→64→128 conv blocks on small volumetric patches.
Included to show the 3-D approach even though main training uses 2-D.
"""

import torch
import torch.nn as nn

from .. import config as C


class CNN3D(nn.Module):
    """
    Simple 3D CNN for volumetric classification.
    Input: (B, 1, D, H, W) — e.g. (B, 1, 32, 32, 32)
    """

    def __init__(self, in_channels=1, num_classes=C.NUM_CLASSES,
                 dropout=C.DROPOUT):
        super().__init__()

        def block(ic, oc):
            return nn.Sequential(
                nn.Conv3d(ic, oc, 3, padding=1, bias=False),
                nn.BatchNorm3d(oc), nn.ReLU(inplace=True),
                nn.Conv3d(oc, oc, 3, padding=1, bias=False),
                nn.BatchNorm3d(oc), nn.ReLU(inplace=True),
                nn.MaxPool3d(2),
            )

        self.features = nn.Sequential(
            block(in_channels, 32),   # /2
            block(32, 64),            # /4
            block(64, 128),           # /8
        )
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.head(self.pool(self.features(x)))

    def get_name(self):
        return "CNN3D"
