"""
EfficientNet-B0 — compound-scaled CNN, best accuracy-per-parameter.
"""

import torch
import torch.nn as nn
import torchvision.models as models

from .. import config as C


class EfficientNetModel(nn.Module):
    def __init__(self, num_classes=C.NUM_CLASSES, pretrained=True,
                 in_channels=C.IN_CHANNELS, dropout=C.DROPOUT):
        super().__init__()
        base = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        )

        if in_channels != 3:
            old = base.features[0][0]
            base.features[0][0] = nn.Conv2d(
                in_channels, old.out_channels,
                kernel_size=old.kernel_size, stride=old.stride,
                padding=old.padding, bias=False,
            )
            if pretrained:
                with torch.no_grad():
                    base.features[0][0].weight[:] = old.weight.mean(dim=1, keepdim=True)

        self.features = base.features
        self.pool = base.avgpool
        in_feat = base.classifier[1].in_features
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_feat, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.head(torch.flatten(x, 1))

    def get_name(self):
        return "EfficientNet_B0"
