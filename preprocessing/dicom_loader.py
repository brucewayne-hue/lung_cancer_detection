"""
Load DICOM / MHD / standard images.
"""

import os, logging
from pathlib import Path
from typing import Tuple, Dict, Any, List

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# Optional heavy imports — graceful fallback
try:
    import pydicom; _PYDICOM = True
except ImportError:
    _PYDICOM = False

try:
    import SimpleITK as sitk; _SITK = True
except ImportError:
    _SITK = False


class DicomLoader:
    """Unified medical-image loader."""

    @staticmethod
    def load_dicom_series(directory: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Load a DICOM series → 3-D volume + metadata."""
        if not _PYDICOM:
            raise ImportError("pip install pydicom")

        slices = []
        for f in sorted(os.listdir(directory)):
            fp = os.path.join(directory, f)
            try:
                ds = pydicom.dcmread(fp, force=True)
                if hasattr(ds, "pixel_array"):
                    arr = ds.pixel_array.astype(np.float64)
                    slope = float(getattr(ds, "RescaleSlope", 1))
                    intercept = float(getattr(ds, "RescaleIntercept", 0))
                    slices.append(arr * slope + intercept)
            except Exception:
                continue

        if not slices:
            raise FileNotFoundError(f"No DICOM in {directory}")

        volume = np.stack(slices, axis=0)
        ds0 = pydicom.dcmread(os.path.join(directory, sorted(os.listdir(directory))[0]), force=True)
        meta = {
            "spacing": [
                float(getattr(ds0, "SliceThickness", 1.0)),
                *[float(x) for x in getattr(ds0, "PixelSpacing", [1.0, 1.0])],
            ]
        }
        return volume, meta

    @staticmethod
    def load_mhd(filepath: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Load .mhd/.raw (e.g. LUNA16)."""
        if not _SITK:
            raise ImportError("pip install SimpleITK")
        img = sitk.ReadImage(filepath)
        return sitk.GetArrayFromImage(img).astype(np.float64), {
            "spacing": list(img.GetSpacing()),
            "origin": list(img.GetOrigin()),
        }

    @staticmethod
    def load_image(filepath: str, size: Tuple[int, int] = (224, 224)) -> np.ndarray:
        """Load a standard image file (PNG / JPG) — for the Kaggle dataset."""
        img = Image.open(filepath).convert("RGB").resize(size, Image.BILINEAR)
        return np.array(img, dtype=np.float32)
