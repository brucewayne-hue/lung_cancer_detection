"""
Trainer — training loop with MLflow tracking and K-Fold CV.
AdamW + CosineAnnealing, AMP, EarlyStopping, model checkpoint.
"""

import logging, time, copy
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

import mlflow
import mlflow.pytorch

from .losses import FocalLoss
from .metrics import compute_metrics
from .. import config as C

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────
#  Early stopping helper
# ────────────────────────────────────────────────

class EarlyStopping:
    def __init__(self, patience=C.EARLY_STOP_PATIENCE):
        self.patience = patience
        self.best = -np.inf
        self.counter = 0
        self.triggered = False

    def step(self, score: float) -> bool:
        if score > self.best + 1e-4:
            self.best = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True
        return self.triggered


# ────────────────────────────────────────────────
#  MLflow helpers
# ────────────────────────────────────────────────

def _setup_mlflow():
    """Configure MLflow tracking URI and experiment."""
    mlflow.set_tracking_uri(C.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(C.MLFLOW_EXPERIMENT)


# ────────────────────────────────────────────────
#  Trainer
# ────────────────────────────────────────────────

class Trainer:
    """
    Usage:
        trainer = Trainer(model)
        results = trainer.fit(train_loader, val_loader)
        results = trainer.fit_kfold(folds)
    """

    def __init__(self, model: nn.Module, device=None, model_name=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.name = model_name or getattr(model, "get_name", lambda: "model")()
        self.scaler = GradScaler() if C.USE_AMP else None

        self.history: Dict[str, list] = dict(
            train_loss=[], val_loss=[], train_acc=[], val_acc=[], lr=[]
        )

    # ── One epoch ────────────────────────────────
    def _run_epoch(self, loader, criterion, optimizer=None):
        training = optimizer is not None
        self.model.train(training)
        total_loss, correct, total = 0.0, 0, 0
        all_preds, all_labels, all_probs = [], [], []

        for imgs, labels in (tqdm(loader, leave=False, desc="train" if training else "val")
                             if training else loader):
            imgs, labels = imgs.to(self.device), labels.to(self.device)

            if training:
                optimizer.zero_grad()

            with autocast(enabled=bool(self.scaler)):
                out = self.model(imgs)
                loss = criterion(out, labels)

            if training:
                if self.scaler:
                    self.scaler.scale(loss).backward()
                    self.scaler.step(optimizer)
                    self.scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            preds = out.argmax(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(torch.softmax(out, 1).detach().cpu().numpy())

        return {
            "loss": total_loss / max(total, 1),
            "acc":  correct / max(total, 1),
            "preds": np.array(all_preds),
            "labels": np.array(all_labels),
            "probs": np.array(all_probs),
        }

    # ── Full training run (single split) ─────────
    def fit(self, train_loader: DataLoader, val_loader: DataLoader,
            epochs=C.EPOCHS, save_dir=None,
            log_mlflow: bool = True, run_name: str = None) -> Dict[str, Any]:
        save_dir = Path(save_dir or C.MODEL_DIR)
        save_dir.mkdir(parents=True, exist_ok=True)

        criterion = FocalLoss()
        optimizer = torch.optim.AdamW(self.model.parameters(),
                                       lr=C.LR, weight_decay=C.WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2
        )
        es = EarlyStopping()
        best_acc = 0.0

        # Reset history for this run
        self.history = dict(train_loss=[], val_loss=[], train_acc=[], val_acc=[], lr=[])

        logger.info(f"Training {self.name} on {self.device} for ≤{epochs} epochs")

        # ── MLflow context ──
        if log_mlflow:
            _setup_mlflow()
            ctx = mlflow.start_run(run_name=run_name or f"{self.name}_train")
        else:
            from contextlib import nullcontext
            ctx = nullcontext()

        with ctx:
            if log_mlflow:
                mlflow.log_params({
                    "model": self.name,
                    "epochs": epochs,
                    "batch_size": C.BATCH_SIZE,
                    "lr": C.LR,
                    "weight_decay": C.WEIGHT_DECAY,
                    "dropout": C.DROPOUT,
                    "focal_gamma": C.FOCAL_GAMMA,
                    "focal_alpha": C.FOCAL_ALPHA,
                    "img_size": C.IMG_SIZE,
                    "optimizer": "AdamW",
                    "scheduler": "CosineAnnealingWarmRestarts",
                    "amp": C.USE_AMP,
                })

            for epoch in range(1, epochs + 1):
                t = self._run_epoch(train_loader, criterion, optimizer)
                v = self._run_epoch(val_loader,   criterion)

                scheduler.step()
                lr = optimizer.param_groups[0]["lr"]

                self.history["train_loss"].append(t["loss"])
                self.history["val_loss"].append(v["loss"])
                self.history["train_acc"].append(t["acc"])
                self.history["val_acc"].append(v["acc"])
                self.history["lr"].append(lr)

                logger.info(
                    f"Epoch {epoch:3d}/{epochs}  "
                    f"train_loss={t['loss']:.4f}  train_acc={t['acc']:.4f}  "
                    f"val_loss={v['loss']:.4f}  val_acc={v['acc']:.4f}  lr={lr:.6f}"
                )

                # MLflow per-epoch logging
                if log_mlflow:
                    mlflow.log_metrics({
                        "train_loss": t["loss"],
                        "train_acc": t["acc"],
                        "val_loss": v["loss"],
                        "val_acc": v["acc"],
                        "lr": lr,
                    }, step=epoch)

                # Checkpoint
                if v["acc"] > best_acc:
                    best_acc = v["acc"]
                    path = save_dir / f"{self.name}_best.pth"
                    torch.save(self.model.state_dict(), path)
                    logger.info(f"  ↳ saved {path.name}  (val_acc={best_acc:.4f})")

                if es.step(v["acc"]):
                    logger.info(f"  ↳ early stopping at epoch {epoch}")
                    break

            # Final val metrics
            v = self._run_epoch(val_loader, criterion)
            metrics = compute_metrics(v["labels"], v["preds"], v["probs"])

            if log_mlflow:
                mlflow.log_metrics({
                    f"final_{k}": val for k, val in metrics.items()
                })
                # Log model artifact
                try:
                    mlflow.pytorch.log_model(self.model, "model")
                except Exception as e:
                    logger.warning(f"Could not log model to MLflow: {e}")

        return {"history": self.history, "best_val_acc": best_acc, "metrics": metrics}

    # ── K-Fold Cross Validation ──────────────────
    def fit_kfold(self, folds: List[Dict], epochs=C.EPOCHS,
                  save_dir=None) -> Dict[str, Any]:
        """
        Train on K folds with MLflow tracking.

        Args:
            folds: list of dicts from get_kfold_datasets()
            epochs: max epochs per fold
            save_dir: where to save checkpoints

        Returns:
            dict with per-fold results and aggregated stats
        """
        save_dir = Path(save_dir or C.MODEL_DIR)
        save_dir.mkdir(parents=True, exist_ok=True)
        _setup_mlflow()

        initial_state = copy.deepcopy(self.model.state_dict())
        fold_results = []

        with mlflow.start_run(run_name=f"{self.name}_kfold_{len(folds)}"):
            mlflow.log_params({
                "model": self.name,
                "k_folds": len(folds),
                "epochs_per_fold": epochs,
                "batch_size": C.BATCH_SIZE,
                "lr": C.LR,
                "weight_decay": C.WEIGHT_DECAY,
                "optimizer": "AdamW",
                "amp": C.USE_AMP,
            })

            for fold_info in folds:
                fold_idx = fold_info["fold"]
                logger.info(f"\n{'='*50}\n  Fold {fold_idx}/{len(folds)}\n{'='*50}")

                # Reset model weights for each fold
                self.model.load_state_dict(copy.deepcopy(initial_state))

                with mlflow.start_run(
                    run_name=f"{self.name}_fold{fold_idx}",
                    nested=True
                ):
                    mlflow.log_param("fold", fold_idx)
                    mlflow.log_param("n_train", fold_info["n_train"])
                    mlflow.log_param("n_val", fold_info["n_val"])

                    result = self.fit(
                        fold_info["train_loader"],
                        fold_info["val_loader"],
                        epochs=epochs,
                        save_dir=save_dir,
                        log_mlflow=True,
                        run_name=None,  # Already in a nested run
                    )

                    result["fold"] = fold_idx
                    fold_results.append(result)

                    logger.info(
                        f"  Fold {fold_idx} done — "
                        f"best_val_acc={result['best_val_acc']:.4f}"
                    )

            # Aggregate results across folds
            accs = [r["best_val_acc"] for r in fold_results]
            all_metrics = {}
            for key in fold_results[0]["metrics"]:
                values = [r["metrics"][key] for r in fold_results]
                all_metrics[f"mean_{key}"] = float(np.mean(values))
                all_metrics[f"std_{key}"] = float(np.std(values))

            mlflow.log_metrics({
                "kfold_mean_val_acc": float(np.mean(accs)),
                "kfold_std_val_acc": float(np.std(accs)),
                **all_metrics,
            })

            logger.info(
                f"\nK-Fold Summary ({len(folds)} folds):\n"
                f"  val_acc = {np.mean(accs):.4f} ± {np.std(accs):.4f}\n"
                + "\n".join(
                    f"  {k} = {v:.4f}" for k, v in all_metrics.items()
                    if k.startswith("mean_")
                )
            )

        return {
            "fold_results": fold_results,
            "mean_val_acc": float(np.mean(accs)),
            "std_val_acc": float(np.std(accs)),
            "aggregated_metrics": all_metrics,
        }

    # ── Evaluate on test set ─────────────────────
    @torch.no_grad()
    def evaluate(self, test_loader: DataLoader) -> Dict[str, Any]:
        """Run model on test set and return metrics + arrays."""
        v = self._run_epoch(test_loader, FocalLoss())
        metrics = compute_metrics(v["labels"], v["preds"], v["probs"])
        return {**metrics, "preds": v["preds"], "labels": v["labels"], "probs": v["probs"]}
