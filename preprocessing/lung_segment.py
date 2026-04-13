"""
Lung segmentation via morphological operations.
Steps: threshold → fill → erode/dilate → keep largest components.
"""

import numpy as np
from scipy import ndimage
from skimage import measure, morphology


class LungSegmenter:
    """Segment lung parenchyma from a CT slice or volume."""

    def __init__(self, threshold: float = -400.0):
        self.threshold = threshold

    def segment_slice(self, img: np.ndarray) -> np.ndarray:
        """Returns a binary lung mask for one 2-D slice (expects HU values)."""
        binary = img < self.threshold
        binary = morphology.remove_small_objects(binary, min_size=100)

        labels = measure.label(binary)
        regions = sorted(measure.regionprops(labels), key=lambda r: r.area, reverse=True)

        mask = np.zeros_like(img, dtype=np.uint8)
        for r in regions[:2]:
            if r.area > 500:
                mask[labels == r.label] = 1

        mask = ndimage.binary_fill_holes(mask).astype(np.uint8)
        struct = morphology.disk(3)
        mask = morphology.binary_closing(mask, struct).astype(np.uint8)
        return mask

    def segment_volume(self, vol: np.ndarray) -> np.ndarray:
        """Segment every slice of a 3-D volume."""
        return np.stack([self.segment_slice(vol[i]) for i in range(vol.shape[0])])

    @staticmethod
    def apply_mask(vol: np.ndarray, mask: np.ndarray) -> np.ndarray:
        result = vol.copy()
        result[mask == 0] = 0.0
        return result
