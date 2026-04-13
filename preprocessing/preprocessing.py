"""
CT preprocessing: HU windowing, resampling, denoising, CLAHE, normalisation.
Each step can be toggled independently.
"""

import numpy as np
import cv2
from scipy.ndimage import zoom as scipy_zoom, gaussian_filter

from .. import config as C


class PreprocessingPipeline:
    """Apply the full preprocessing chain to a 3-D volume or a 2-D slice."""

    # ── Individual steps ─────────────────────────────

    @staticmethod
    def hu_window(vol, center=C.HU_WINDOW_CENTER, width=C.HU_WINDOW_WIDTH):
        lo, hi = center - width / 2, center + width / 2
        return ((np.clip(vol, lo, hi) - lo) / (hi - lo)).astype(np.float32)

    @staticmethod
    def resample(vol, spacing, target=(1.0, 1.0, 1.0)):
        factor = np.array(spacing) / np.array(target)
        return scipy_zoom(vol, factor, order=1).astype(np.float32)

    @staticmethod
    def denoise(vol, sigma=C.GAUSSIAN_SIGMA):
        return gaussian_filter(vol, sigma=sigma).astype(np.float32)

    @staticmethod
    def clahe_slice(img, clip=C.CLAHE_CLIP, grid=C.CLAHE_GRID):
        """Apply CLAHE to one 2-D slice (expects [0,1] float)."""
        u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        cl = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid)
        return cl.apply(u8).astype(np.float32) / 255.0

    @staticmethod
    def normalise(vol):
        mu, std = vol.mean(), vol.std()
        return ((vol - mu) / max(std, 1e-8)).astype(np.float32)

    # ── Convenience pipelines ────────────────────────

    def process_volume(self, vol, spacing=None):
        """Full pipeline for a 3-D DICOM / MHD volume."""
        vol = self.hu_window(vol)
        if spacing is not None:
            vol = self.resample(vol, spacing)
        vol = self.denoise(vol)
        for i in range(vol.shape[0]):
            vol[i] = self.clahe_slice(vol[i])
        vol = self.normalise(vol)
        return vol

    def process_image(self, img):
        """Lightweight pipeline for a 2-D image (Kaggle dataset)."""
        if img.max() > 1:
            img = img.astype(np.float32) / 255.0
        # For RGB, process each channel
        if img.ndim == 3 and img.shape[2] == 3:
            for c in range(3):
                img[:, :, c] = self.clahe_slice(img[:, :, c])
        else:
            img = self.clahe_slice(img)
        return self.normalise(img)
