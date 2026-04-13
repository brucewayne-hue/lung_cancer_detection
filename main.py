"""
main.py — CLI entry point.

Usage:
  python main.py test                                                     # smoke test
  python main.py train   --model resnet50 --dataset kaggle                # train one model
  python main.py train   --model resnet50 --dataset kaggle --kfold        # K-fold CV
  python main.py trainall --dataset kaggle                                # train all models
  python main.py trainall --dataset combined --kfold                      # K-fold on combined
  python main.py eval    --model resnet50 --dataset kaggle
  python main.py demo                                                     # launch FastAPI
  python main.py mlflow                                                   # launch MLflow UI
"""

import argparse, logging, sys, os, subprocess
from pathlib import Path

import numpy as np
import torch

# ── project imports ──
sys.path.insert(0, str(Path(__file__).parent.parent))
from lung_cancer_detection.config import (NUM_CLASSES, IN_CHANNELS, SEED, MODEL_DIR, RESULTS_DIR,
                                           EPOCHS, BATCH_SIZE, IMG_SIZE, K_FOLDS)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════
#  Model registry (only 2 trainable classification models)
# ═══════════════════════════════════════════════════
MODEL_REGISTRY = {
    "resnet50":      ("lung_cancer_detection.models.resnet",       "ResNetModel"),
    "efficientnet":  ("lung_cancer_detection.models.efficientnet", "EfficientNetModel"),
}


def build_model(name: str):
    """Instantiate a model by short name."""
    import importlib
    mod_path, cls_name = MODEL_REGISTRY[name]
    mod = importlib.import_module(mod_path)
    cls = getattr(mod, cls_name)
    model = cls(num_classes=NUM_CLASSES, in_channels=IN_CHANNELS)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info(f"Built {name}  ({n_params:.1f}M params)")
    return model


# ═══════════════════════════════════════════════════
#  Commands
# ═══════════════════════════════════════════════════

def cmd_test():
    """Quick forward-pass test on every model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randn(2, IN_CHANNELS, IMG_SIZE, IMG_SIZE, device=device)

    passed, failed = 0, 0
    for name in MODEL_REGISTRY:
        try:
            m = build_model(name).to(device)
            m.eval()
            with torch.no_grad():
                o = m(x)
            assert o.shape == (2, NUM_CLASSES)
            logger.info(f"  ✓ {name:20s}  output={tuple(o.shape)}")
            passed += 1
        except Exception as e:
            logger.error(f"  ✗ {name}: {e}")
            failed += 1

    # UNet (segmentation — different I/O)
    try:
        from lung_cancer_detection.models.unet import UNet
        u = UNet(in_channels=1, num_classes=2).to(device)
        seg_in = torch.randn(2, 1, 256, 256, device=device)
        o = u(seg_in)
        logger.info(f"  ✓ {'UNet':20s}  output={tuple(o.shape)}")
        passed += 1
    except Exception as e:
        logger.error(f"  ✗ UNet: {e}"); failed += 1

    # 3D-CNN
    try:
        from lung_cancer_detection.models.cnn3d import CNN3D
        c = CNN3D(in_channels=1, num_classes=NUM_CLASSES).to(device)
        vol = torch.randn(2, 1, 32, 32, 32, device=device)
        o = c(vol)
        logger.info(f"  ✓ {'CNN3D':20s}  output={tuple(o.shape)}")
        passed += 1
    except Exception as e:
        logger.error(f"  ✗ CNN3D: {e}"); failed += 1

    logger.info(f"\n{passed} passed / {failed} failed")


def cmd_train(model_name, dataset, epochs, use_kfold, k_folds):
    from lung_cancer_detection.data.dataset import get_dataloaders, get_kfold_datasets
    from lung_cancer_detection.training.trainer import Trainer

    model = build_model(model_name)

    if use_kfold:
        logger.info(f"Starting {k_folds}-fold cross validation on '{dataset}' dataset")
        folds = get_kfold_datasets(dataset_name=dataset, k=k_folds)
        trainer = Trainer(model, model_name=model.get_name())
        results = trainer.fit_kfold(folds, epochs=epochs)
        logger.info(f"K-Fold val_acc = {results['mean_val_acc']:.4f} ± {results['std_val_acc']:.4f}")
    else:
        train_ld, val_ld, _ = get_dataloaders(dataset_name=dataset, batch_size=BATCH_SIZE)
        trainer = Trainer(model, model_name=model.get_name())
        results = trainer.fit(train_ld, val_ld, epochs=epochs)
        logger.info(f"Best val_acc = {results['best_val_acc']:.4f}")

    return results


def cmd_train_all(dataset, epochs, use_kfold, k_folds):
    from lung_cancer_detection.data.dataset import get_dataloaders, get_kfold_datasets
    from lung_cancer_detection.training.trainer import Trainer
    from lung_cancer_detection.training.metrics import plot_history

    results_all = {}

    if use_kfold:
        folds = get_kfold_datasets(dataset_name=dataset, k=k_folds)

    for name in MODEL_REGISTRY:
        logger.info(f"\n{'='*50}\n  Training {name}\n{'='*50}")
        model = build_model(name)
        trainer = Trainer(model, model_name=model.get_name())

        if use_kfold:
            results = trainer.fit_kfold(folds, epochs=epochs)
            results_all[name] = results
        else:
            train_ld, val_ld, test_ld = get_dataloaders(dataset_name=dataset,
                                                         batch_size=BATCH_SIZE)
            results = trainer.fit(train_ld, val_ld, epochs=epochs)
            plot_history(results["history"],
                         str(RESULTS_DIR / f"history_{name}.png"))
            results_all[name] = results

    if not use_kfold:
        # Evaluate all on test set
        from lung_cancer_detection.training.metrics import (compute_metrics, plot_confusion_matrix,
                                                              plot_roc_curves, print_report,
                                                              benchmark_inference)
        import pandas as pd

        _, _, test_ld = get_dataloaders(dataset_name=dataset, batch_size=BATCH_SIZE)

        rows = []
        for name in MODEL_REGISTRY:
            model = build_model(name)
            wf = MODEL_DIR / f"{model.get_name()}_best.pth"
            if wf.exists():
                model.load_state_dict(torch.load(wf, map_location="cpu"))
            model.eval()

            trainer = Trainer(model, model_name=model.get_name())
            ev = trainer.evaluate(test_ld)
            ev["inference_ms"] = benchmark_inference(model)
            ev["model"] = name
            rows.append(ev)

            plot_confusion_matrix(ev["labels"], ev["preds"],
                                  str(RESULTS_DIR / f"cm_{name}.png"))
            plot_roc_curves(ev["labels"], ev["probs"],
                            str(RESULTS_DIR / f"roc_{name}.png"))
            print_report(ev["labels"], ev["preds"])

        df = pd.DataFrame(rows)[["model", "accuracy", "sensitivity", "specificity",
                                  "precision", "f1", "auc", "kappa", "inference_ms"]]
        df.to_csv(RESULTS_DIR / "comparison.csv", index=False)
        logger.info(f"\n{df.to_string(index=False)}")
        logger.info(f"\nResults saved to {RESULTS_DIR}")


def cmd_eval(model_name, dataset):
    from lung_cancer_detection.data.dataset import get_dataloaders
    from lung_cancer_detection.training.trainer import Trainer
    from lung_cancer_detection.training.metrics import (plot_confusion_matrix, plot_roc_curves,
                                                         print_report, benchmark_inference)

    _, _, test_ld = get_dataloaders(dataset_name=dataset, batch_size=BATCH_SIZE)
    model = build_model(model_name)
    wf = MODEL_DIR / f"{model.get_name()}_best.pth"
    if wf.exists():
        model.load_state_dict(torch.load(wf, map_location="cpu"))

    trainer = Trainer(model, model_name=model.get_name())
    ev = trainer.evaluate(test_ld)
    print_report(ev["labels"], ev["preds"])
    plot_confusion_matrix(ev["labels"], ev["preds"],
                          str(RESULTS_DIR / f"cm_{model_name}.png"))
    plot_roc_curves(ev["labels"], ev["probs"],
                    str(RESULTS_DIR / f"roc_{model_name}.png"))

    ms = benchmark_inference(model)
    logger.info(f"Inference: {ms:.1f} ms/image")


def cmd_demo():
    """Launch FastAPI server."""
    api_module = "lung_cancer_detection.api:app"
    logger.info("Starting FastAPI server at http://localhost:8000")
    subprocess.run([
        sys.executable, "-m", "uvicorn",
        api_module,
        "--host", "0.0.0.0",
        "--port", "8000",
        "--reload",
    ])


def cmd_mlflow():
    """Launch MLflow UI."""
    from lung_cancer_detection.config import MLFLOW_TRACKING_URI
    logger.info(f"Starting MLflow UI at http://localhost:5000")
    logger.info(f"Tracking URI: {MLFLOW_TRACKING_URI}")
    subprocess.run([
        sys.executable, "-m", "mlflow", "ui",
        "--backend-store-uri", MLFLOW_TRACKING_URI,
        "--host", "0.0.0.0",
        "--port", "5000",
    ])


# ═══════════════════════════════════════════════════
#  Argument parser
# ═══════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(description="Lung Cancer Detection v2.0")
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("test",  help="Smoke-test all models")
    sub.add_parser("demo",  help="Launch FastAPI server")
    sub.add_parser("mlflow", help="Launch MLflow UI")

    # Train one model
    t = sub.add_parser("train", help="Train one model")
    t.add_argument("--model", required=True, choices=list(MODEL_REGISTRY))
    t.add_argument("--dataset", default="kaggle",
                   choices=["kaggle", "lc25000", "combined"],
                   help="Dataset to train on")
    t.add_argument("--epochs", type=int, default=EPOCHS)
    t.add_argument("--kfold", action="store_true",
                   help="Use K-fold cross validation")
    t.add_argument("--folds", type=int, default=K_FOLDS,
                   help="Number of folds for K-fold CV")

    # Train all models
    ta = sub.add_parser("trainall", help="Train all models + generate results")
    ta.add_argument("--dataset", default="kaggle",
                    choices=["kaggle", "lc25000", "combined"])
    ta.add_argument("--epochs", type=int, default=EPOCHS)
    ta.add_argument("--kfold", action="store_true")
    ta.add_argument("--folds", type=int, default=K_FOLDS)

    # Evaluate
    e = sub.add_parser("eval", help="Evaluate a trained model")
    e.add_argument("--model", required=True, choices=list(MODEL_REGISTRY))
    e.add_argument("--dataset", default="kaggle",
                   choices=["kaggle", "lc25000", "combined"])

    args = p.parse_args()
    torch.manual_seed(SEED); np.random.seed(SEED)

    if args.cmd == "test":
        cmd_test()
    elif args.cmd == "train":
        cmd_train(args.model, args.dataset, args.epochs, args.kfold, args.folds)
    elif args.cmd == "trainall":
        cmd_train_all(args.dataset, args.epochs, args.kfold, args.folds)
    elif args.cmd == "eval":
        cmd_eval(args.model, args.dataset)
    elif args.cmd == "demo":
        cmd_demo()
    elif args.cmd == "mlflow":
        cmd_mlflow()
    else:
        p.print_help()


if __name__ == "__main__":
    main()
