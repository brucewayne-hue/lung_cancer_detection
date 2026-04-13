"""
2-D U-Net — encoder-decoder with skip connections for segmentation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class _DoubleConv(nn.Module):
    def __init__(self, ic, oc):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ic, oc, 3, padding=1, bias=False), nn.BatchNorm2d(oc), nn.ReLU(True),
            nn.Conv2d(oc, oc, 3, padding=1, bias=False), nn.BatchNorm2d(oc), nn.ReLU(True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """
    Standard U-Net (4-level).
    Input:  (B, in_ch, H, W)
    Output: (B, n_cls, H, W)   — same spatial size
    """

    def __init__(self, in_channels=1, num_classes=2):
        super().__init__()
        # Encoder
        self.e1 = _DoubleConv(in_channels, 64)
        self.e2 = _DoubleConv(64, 128)
        self.e3 = _DoubleConv(128, 256)
        self.e4 = _DoubleConv(256, 512)
        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.b = _DoubleConv(512, 1024)

        # Decoder
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.d4 = _DoubleConv(1024, 512)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.d3 = _DoubleConv(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.d2 = _DoubleConv(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.d1 = _DoubleConv(128, 64)

        self.out = nn.Conv2d(64, num_classes, 1)

    def forward(self, x):
        # Encoder
        s1 = self.e1(x);                x = self.pool(s1)
        s2 = self.e2(x);                x = self.pool(s2)
        s3 = self.e3(x);                x = self.pool(s3)
        s4 = self.e4(x);                x = self.pool(s4)

        x = self.b(x)

        # Decoder + skip
        x = self.d4(torch.cat([s4, self._pad(self.up4(x), s4)], 1))
        x = self.d3(torch.cat([s3, self._pad(self.up3(x), s3)], 1))
        x = self.d2(torch.cat([s2, self._pad(self.up2(x), s2)], 1))
        x = self.d1(torch.cat([s1, self._pad(self.up1(x), s1)], 1))

        return self.out(x)

    @staticmethod
    def _pad(x, ref):
        """Pad x so it matches ref's spatial dims."""
        dy = ref.size(2) - x.size(2)
        dx = ref.size(3) - x.size(3)
        return F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])

    def get_name(self):
        return "UNet"
