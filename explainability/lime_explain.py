"""
LIME — Local Interpretable Model-agnostic Explanations.
Highlights which superpixel regions drive the prediction.
Complementary to Grad-CAM: model-agnostic vs gradient-based.
"""

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from lime import lime_image
from skimage.segmentation import mark_boundaries

from .. import config as C


class LIMEExplainer:
    """
    Usage:
        explainer = LIMEExplainer(model)
        explanation = explainer.generate(pil_image)
        overlay     = explainer.overlay(pil_image, explanation)
    """

    def __init__(self, model: nn.Module, device=None):
        self.model = model
        self.model.eval()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.transform = T.Compose([
            T.Resize((C.IMG_SIZE, C.IMG_SIZE)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        self.explainer = lime_image.LimeImageExplainer(random_state=C.SEED)

    def _batch_predict(self, images: np.ndarray) -> np.ndarray:
        """
        Wrapper for LIME — takes numpy batch (N, H, W, 3) uint8,
        returns probability array (N, num_classes).
        """
        self.model.eval()
        batch = []
        for img_np in images:
            pil = Image.fromarray(img_np.astype(np.uint8))
            tensor = self.transform(pil)
            batch.append(tensor)

        batch_tensor = torch.stack(batch).to(self.device)
        with torch.no_grad():
            logits = self.model(batch_tensor)
            probs = torch.softmax(logits, dim=1)
        return probs.cpu().numpy()

    def generate(self, pil_image: Image.Image,
                 num_samples: int = None,
                 num_features: int = None):
        """
        Generate LIME explanation for a PIL image.

        Args:
            pil_image: input PIL Image (RGB)
            num_samples: number of perturbations (default from config)
            num_features: number of top features to return

        Returns:
            lime ImageExplanation object
        """
        num_samples = num_samples or C.LIME_NUM_SAMPLES
        num_features = num_features or C.LIME_NUM_FEATURES

        # LIME expects a numpy RGB image
        img_resized = pil_image.resize((C.IMG_SIZE, C.IMG_SIZE))
        img_np = np.array(img_resized)

        explanation = self.explainer.explain_instance(
            img_np,
            self._batch_predict,
            top_labels=C.NUM_CLASSES,
            hide_color=0,
            num_samples=num_samples,
            num_features=num_features,
            random_seed=C.SEED,
        )
        return explanation

    def overlay(self, pil_image: Image.Image, explanation,
                target_class: int = None,
                positive_only: bool = False) -> np.ndarray:
        """
        Create a visual overlay showing LIME superpixels.

        Args:
            pil_image: original PIL image
            explanation: LIME explanation object from generate()
            target_class: class to explain (None → top predicted)
            positive_only: if True, show only positive contributions

        Returns:
            overlay image as numpy array (H, W, 3) uint8
        """
        if target_class is None:
            target_class = explanation.top_labels[0]

        # Get image with boundaries
        temp, mask = explanation.get_image_and_mask(
            target_class,
            positive_only=positive_only,
            num_features=C.LIME_NUM_FEATURES,
            hide_rest=False,
        )

        # Mark boundaries on the image
        overlay = mark_boundaries(
            temp / 255.0 if temp.max() > 1.0 else temp,
            mask,
            color=(0, 1, 0),   # Green boundaries for positive
            mode="thick",
        )

        return (np.clip(overlay, 0, 1) * 255).astype(np.uint8)

    def get_heatmap(self, explanation, target_class: int = None) -> np.ndarray:
        """
        Get a continuous heatmap from LIME explanation.

        Returns:
            heatmap (H, W) with values indicating feature importance
        """
        if target_class is None:
            target_class = explanation.top_labels[0]

        # Build heatmap from segment weights
        segments = explanation.segments
        weights = dict(explanation.local_exp[target_class])

        heatmap = np.zeros(segments.shape, dtype=np.float64)
        for seg_id, weight in weights.items():
            heatmap[segments == seg_id] = weight

        # Normalize to [0, 1]
        if heatmap.max() != heatmap.min():
            heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())

        return heatmap.astype(np.float32)
