"""
Grad-CAM — the only XAI method we need for a mini project.
Highlights which image regions drive the prediction.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2


class GradCAM:
    """
    Usage:
        cam = GradCAM(model)
        heatmap = cam.generate(input_tensor)          # (H, W) [0,1]
        overlay  = cam.overlay(original_img, heatmap)  # (H, W, 3) uint8
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module = None):
        self.model = model
        self.model.eval()
        self._act = None
        self._grad = None

        layer = target_layer or self._last_conv()
        layer.register_forward_hook(self._fwd_hook)
        layer.register_full_backward_hook(self._bwd_hook)

    # ── hook helpers ──────────────────────────────
    def _last_conv(self):
        last = None
        for m in self.model.modules():
            if isinstance(m, nn.Conv2d):
                last = m
        if last is None:
            raise ValueError("No Conv2d found")
        return last

    def _fwd_hook(self, _, __, out):
        self._act = out.detach()

    def _bwd_hook(self, _, __, grad_out):
        self._grad = grad_out[0].detach()

    # ── core ──────────────────────────────────────
    def generate(self, x: torch.Tensor, target_class: int = None) -> np.ndarray:
        """
        Args:
            x: (1, C, H, W) tensor
            target_class: class index (None → argmax)
        Returns:
            heatmap (H_in, W_in) normalised to [0, 1]
        """
        out = self.model(x)
        cls = target_class if target_class is not None else out.argmax(1).item()

        self.model.zero_grad()
        one_hot = torch.zeros_like(out)
        one_hot[0, cls] = 1
        out.backward(gradient=one_hot)

        weights = self._grad.mean(dim=[2, 3], keepdim=True)     # (1, C, 1, 1)
        cam = F.relu((weights * self._act).sum(dim=1)).squeeze() # (h, w)
        cam = cam.cpu().numpy()
        if cam.max() > 0:
            cam /= cam.max()
        return cv2.resize(cam, (x.shape[3], x.shape[2]))

    # ── overlay helper ────────────────────────────
    @staticmethod
    def overlay(image: np.ndarray, heatmap: np.ndarray,
                alpha: float = 0.4) -> np.ndarray:
        """Blend heatmap on top of the original image."""
        if image.ndim == 2:
            image = cv2.cvtColor(
                (np.clip(image, 0, 1) * 255).astype(np.uint8) if image.max() <= 1 else image.astype(np.uint8),
                cv2.COLOR_GRAY2RGB,
            )
        elif image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)

        color_map = cv2.applyColorMap((heatmap * 255).astype(np.uint8),
                                       cv2.COLORMAP_JET)
        return cv2.addWeighted(image, 1 - alpha, color_map, alpha, 0)
