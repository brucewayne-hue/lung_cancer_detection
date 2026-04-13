# 🫁 Lung Cancer Detection — Deep Learning Mini Project (v2.0)

Deep learning system for classifying chest CT / histopathology images into 4 categories:
**adenocarcinoma · large-cell carcinoma · squamous-cell carcinoma · normal**

## What's New in v2.0

| Feature | v1.0 | v2.0 |
|---------|------|------|
| Datasets | Kaggle CT only | Kaggle CT + **LC25000 histopathology** |
| XAI | Grad-CAM | Grad-CAM + **LIME** |
| Frontend | Streamlit | **FastAPI** + modern SPA |
| Tracking | None | **MLflow** experiment tracking |
| Training | Simple split | Simple split + **K-Fold CV** |

## Project Structure

```
lung_cancer_detection/
├── config.py               # All settings in one place
├── main.py                 # CLI entry point
├── api.py                  # FastAPI REST backend
├── requirements.txt
│
├── data/
│   ├── dataset.py          # Kaggle CT + LC25000 + Combined datasets
│   ├── Data/               # ← Kaggle CT dataset (train/valid/test)
│   └── LC25000/            # ← LC25000 histopathology dataset
│
├── preprocessing/
│   ├── dicom_loader.py     # DICOM / MHD / image loading
│   ├── preprocessing.py    # HU windowing, resampling, CLAHE, normalise
│   └── lung_segment.py     # Morphological lung segmentation
│
├── models/
│   ├── resnet.py           # ResNet50 (pretrained)
│   ├── efficientnet.py     # EfficientNet-B0 (pretrained)
│   ├── cnn3d.py            # Basic 3D-CNN for volumetric data
│   ├── unet.py             # U-Net for segmentation
│   └── ensemble.py         # Soft-voting ensemble
│
├── training/
│   ├── losses.py           # Focal Loss
│   ├── metrics.py          # Accuracy, sensitivity, AUC, confusion matrix
│   └── trainer.py          # Training loop + MLflow + K-Fold CV
│
├── explainability/
│   ├── gradcam.py          # Grad-CAM heatmap
│   └── lime_explain.py     # LIME superpixel explanations
│
├── frontend/
│   ├── index.html          # SPA frontend
│   ├── style.css           # Dark theme design system
│   └── app.js              # UI logic & API calls
│
├── saved_models/           # Auto-created: *.pth checkpoints
├── outputs/                # Auto-created: plots, CSV, confusion matrices
└── mlruns/                 # Auto-created: MLflow tracking data
```

## Quick Start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Download datasets
#    Kaggle CT:  https://www.kaggle.com/datasets/mohamedhanyyy/chest-ctscan-images
#                Unzip into data/Data/
#    LC25000:    https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images
#                Unzip lung images into data/LC25000/

# 3. Verify everything works
python main.py test

# 4. Train a model (simple split)
python main.py train --model resnet50 --dataset kaggle --epochs 30

# 5. Train with K-Fold Cross Validation
python main.py train --model resnet50 --dataset kaggle --kfold --folds 5

# 6. Train on LC25000 dataset
python main.py train --model resnet50 --dataset lc25000 --epochs 30

# 7. Train on combined datasets
python main.py train --model efficientnet --dataset combined --kfold

# 8. Train all models + generate comparison
python main.py trainall --dataset kaggle --epochs 30

# 9. Evaluate
python main.py eval --model resnet50 --dataset kaggle

# 10. Launch web interface (FastAPI)
python main.py demo
#     Open http://localhost:8000

# 11. Launch MLflow UI
python main.py mlflow
#     Open http://localhost:5000
```

## Datasets

| Dataset | Type | Classes | Images |
|---------|------|---------|--------|
| Kaggle CT | CT scans | adenocarcinoma, large cell, squamous cell, normal | ~1,000 |
| LC25000 | Histopathology | adenocarcinoma, squamous cell, normal | ~15,000 |
| Combined | Both | All 4 classes merged | ~16,000 |

## Models

| Model | Type | Params | Notes |
|-------|------|--------|-------|
| ResNet50 | Classification | 23.5M | Pretrained ImageNet, focal loss |
| EfficientNet-B0 | Classification | 4.0M | Best accuracy/size ratio |
| 3D-CNN | Classification | 0.3M | For volumetric patches |
| U-Net | Segmentation | 31M | Nodule boundary delineation |
| Soft Voting | Ensemble | — | Averages ResNet + EfficientNet |

## Training Features

- **Optimizer:** AdamW (lr=1e-4, weight_decay=1e-4)
- **Scheduler:** CosineAnnealingWarmRestarts
- **Loss:** Focal Loss (γ=2, α=0.25)
- **Augmentation:** flip, rotate ±15°, zoom 0.9–1.1×, color jitter
- **Early stopping:** patience=10 on val accuracy
- **Mixed precision:** AMP enabled by default
- **K-Fold CV:** Stratified 5-fold with per-fold + aggregate MLflow logging
- **MLflow:** Tracks params, per-epoch metrics, model artifacts

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Frontend SPA |
| GET | `/api/health` | Health check |
| GET | `/api/models` | List available models |
| POST | `/api/predict` | Image classification |
| POST | `/api/explain/gradcam` | Grad-CAM heatmap |
| POST | `/api/explain/lime` | LIME explanation |
| GET | `/api/metrics` | Training metrics |
| GET | `/api/mlflow/experiments` | MLflow runs |

## Evaluation Metrics

- Accuracy · Sensitivity · Specificity · Precision · F1
- AUC-ROC (per-class curves)
- Cohen's Kappa
- Confusion matrix (normalised)
- Inference time (ms)

## Explainability (XAI)

| Method | Type | Description |
|--------|------|-------------|
| **Grad-CAM** | Gradient-based | Heatmap overlay showing which regions drive the prediction |
| **LIME** | Model-agnostic | Superpixel-based explanation showing which image segments matter |

Both methods are accessible via the web interface and programmatically via the API.
