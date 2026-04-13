"""
ResNet50 — pretrained on ImageNet, fine-tuned for 4-class CT classification.
"""

import torch
import torch.nn as nn
import torchvision.models as models

from .. import config as C


class ResNetModel(nn.Module):
    def __init__(self, num_classes=C.NUM_CLASSES, pretrained=True,
                 in_channels=C.IN_CHANNELS, dropout=C.DROPOUT):
        super().__init__()
        base = models.resnet50(
            weights=models.ResNet50_Weights.DEFAULT if pretrained else None
        )

        # Adapt first conv for non-3-channel input
        if in_channels != 3:
            old = base.conv1
            base.conv1 = nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False)
            if pretrained:
                with torch.no_grad():
                    base.conv1.weight[:] = old.weight.mean(dim=1, keepdim=True)

        # Keep everything up to the global-avg-pool
        self.backbone = nn.Sequential(
            base.conv1, base.bn1, base.relu, base.maxpool,
            base.layer1, base.layer2, base.layer3, base.layer4,
        )
        self.pool = base.avgpool
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(base.fc.in_features, num_classes),
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.pool(x)
        return self.head(torch.flatten(x, 1))

    def get_name(self):
        return "ResNet50"
