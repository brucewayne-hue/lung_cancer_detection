"""
Central configuration — single source of truth for all settings.
"""

from pathlib import Path

# ── Paths ────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" / "Data"
LC25000_DIR = BASE_DIR / "data" / "LC25000"        # Second dataset
MODEL_DIR = BASE_DIR / "saved_models"
RESULTS_DIR = BASE_DIR / "outputs"
FRONTEND_DIR = BASE_DIR / "frontend"

for d in [MODEL_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Dataset ──────────────────────────────────────────
NUM_CLASSES = 4
CLASS_NAMES = ["adenocarcinoma", "large_cell_carcinoma",
               "squamous_cell_carcinoma", "normal"]
IMG_SIZE = 224          # All models expect 224×224
IN_CHANNELS = 3         # RGB (pretrained weights need 3 channels)

# ── Preprocessing toggles ───────────────────────────
HU_WINDOW_CENTER = -600.0
HU_WINDOW_WIDTH = 1500.0
LUNG_THRESHOLD = -400.0
CLAHE_CLIP = 2.0
CLAHE_GRID = (8, 8)
GAUSSIAN_SIGMA = 1.0

# ── Augmentation ─────────────────────────────────────
ROTATION_RANGE = 15      # degrees
ZOOM_RANGE = (0.9, 1.1)
FLIP_PROB = 0.5

# ── Training ─────────────────────────────────────────
SEED = 42
BATCH_SIZE = 16
EPOCHS = 50
LR = 1e-4
WEIGHT_DECAY = 1e-4
DROPOUT = 0.5
EARLY_STOP_PATIENCE = 10
USE_AMP = True           # Mixed precision
NUM_WORKERS = 2

# ── Focal Loss ───────────────────────────────────────
FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.25

# ── K-Fold Cross Validation ─────────────────────────
K_FOLDS = 5

# ── MLflow ───────────────────────────────────────────
MLFLOW_EXPERIMENT = "lung_cancer_detection"
MLFLOW_TRACKING_URI = "file:///" + str(BASE_DIR / "mlruns").replace("\\", "/")

# ── LIME Explainability ─────────────────────────────
LIME_NUM_SAMPLES = 1000
LIME_NUM_FEATURES = 10
