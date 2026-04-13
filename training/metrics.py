"""
Metrics — accuracy, sensitivity, specificity, AUC-ROC, confusion matrix.
Also generates plots (ROC curves, confusion matrix heatmap).
"""

import logging, time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch, torch.nn as nn
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    cohen_kappa_score,
)
from sklearn.preprocessing import label_binarize

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from .. import config as C

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════
#  Compute all metrics from arrays
# ════════════════════════════════════════════════════════

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    y_prob: np.ndarray = None) -> Dict[str, float]:
    """Return a flat dict of all metrics."""
    m: Dict[str, float] = {}

    m["accuracy"]    = accuracy_score(y_true, y_pred)
    m["sensitivity"] = recall_score(y_true, y_pred, average="macro", zero_division=0)
    m["precision"]   = precision_score(y_true, y_pred, average="macro", zero_division=0)
    m["f1"]          = f1_score(y_true, y_pred, average="macro", zero_division=0)
    m["kappa"]       = cohen_kappa_score(y_true, y_pred)

    # Specificity (macro)
    cm = confusion_matrix(y_true, y_pred, labels=range(C.NUM_CLASSES))
    specs = []
    for i in range(C.NUM_CLASSES):
        tn = cm.sum() - cm[i].sum() - cm[:, i].sum() + cm[i, i]
        fp = cm[:, i].sum() - cm[i, i]
        specs.append(tn / max(tn + fp, 1))
    m["specificity"] = float(np.mean(specs))

    if y_prob is not None:
        try:
            yb = label_binarize(y_true, classes=range(C.NUM_CLASSES))
            m["auc"] = roc_auc_score(yb, y_prob, average="macro", multi_class="ovr")
        except ValueError:
            m["auc"] = 0.0
    return m


def print_report(y_true, y_pred):
    print(classification_report(y_true, y_pred, target_names=C.CLASS_NAMES,
                                zero_division=0))


# ════════════════════════════════════════════════════════
#  Plotting helpers
# ════════════════════════════════════════════════════════

def plot_confusion_matrix(y_true, y_pred, save_path: str):
    cm = confusion_matrix(y_true, y_pred, labels=range(C.NUM_CLASSES))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    cm_norm = np.nan_to_num(cm_norm)

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=C.CLASS_NAMES, yticklabels=C.CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (normalised)")
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    logger.info(f"Saved confusion matrix → {save_path}")


def plot_roc_curves(y_true, y_prob, save_path: str):
    from sklearn.metrics import roc_curve, auc
    yb = label_binarize(y_true, classes=range(C.NUM_CLASSES))

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, name in enumerate(C.CLASS_NAMES):
        if yb[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(yb[:, i], y_prob[:, i])
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title("ROC Curves")
    ax.legend(); plt.tight_layout()
    plt.savefig(save_path, dpi=150); plt.close()
    logger.info(f"Saved ROC curves → {save_path}")


def plot_history(history: dict, save_path: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history["train_loss"], label="train"); ax1.plot(history["val_loss"], label="val")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.legend(); ax1.set_title("Loss")

    ax2.plot(history["train_acc"], label="train"); ax2.plot(history["val_acc"], label="val")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.legend(); ax2.set_title("Accuracy")

    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    logger.info(f"Saved training history → {save_path}")


# ════════════════════════════════════════════════════════
#  Inference-time benchmark
# ════════════════════════════════════════════════════════

def benchmark_inference(model: nn.Module, input_shape=(1, 3, 224, 224),
                        device="cpu", n=50) -> float:
    """Return mean inference time in ms."""
    model.eval().to(device)
    x = torch.randn(*input_shape, device=device)
    with torch.no_grad():
        for _ in range(5):          # warmup
            model(x)
        t0 = time.perf_counter()
        for _ in range(n):
            model(x)
        elapsed = (time.perf_counter() - t0) / n * 1000
    return round(elapsed, 2)
