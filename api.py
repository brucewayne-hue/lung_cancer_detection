"""
FastAPI backend — REST API for lung cancer detection.

Run:  uvicorn lung_cancer_detection.api:app --reload --port 8000
      or:  python main.py demo
"""

import sys, io, base64, logging
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

# ── ensure project root is importable ─────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT.parent))

from lung_cancer_detection.config import CLASS_NAMES, NUM_CLASSES, MODEL_DIR, RESULTS_DIR, IMG_SIZE, FRONTEND_DIR
from lung_cancer_detection.models.resnet import ResNetModel
from lung_cancer_detection.models.efficientnet import EfficientNetModel
from lung_cancer_detection.explainability.gradcam import GradCAM
from lung_cancer_detection.explainability.lime_explain import LIMEExplainer

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════
#  Model registry
# ═══════════════════════════════════════════════════

MODEL_OPTIONS = {
    "ResNet50": ResNetModel,
    "EfficientNet-B0": EfficientNetModel,
}

# Global model cache
_models = {}
_device = None

transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def _load_model(name: str):
    """Load model with weights if available."""
    if name in _models:
        return _models[name]

    cls = MODEL_OPTIONS[name]
    model = cls(num_classes=NUM_CLASSES, pretrained=False)

    tag = model.get_name()
    weight_file = MODEL_DIR / f"{tag}_best.pth"
    if weight_file.exists():
        model.load_state_dict(torch.load(weight_file, map_location="cpu"))
        logger.info(f"Loaded weights: {weight_file.name}")
    else:
        logger.warning(f"No saved weights for {name} — demo mode (random init)")

    model.eval().to(_device)
    _models[name] = model
    return model


# ═══════════════════════════════════════════════════
#  App lifecycle
# ═══════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _device
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {_device}")

    # Pre-load default model
    _load_model("ResNet50")
    logger.info("API ready.")
    yield
    # Cleanup
    _models.clear()
    logger.info("API shutdown.")


app = FastAPI(
    title="Lung Cancer Detection API",
    description="Deep learning system for classifying chest CT scans",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount frontend static files
frontend_path = FRONTEND_DIR
if frontend_path.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_path)), name="static")


# ═══════════════════════════════════════════════════
#  Helper functions
# ═══════════════════════════════════════════════════

def _image_to_base64(img_np: np.ndarray) -> str:
    """Convert numpy image to base64 string."""
    pil = Image.fromarray(img_np)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


async def _read_upload(file: UploadFile) -> Image.Image:
    """Read uploaded file into PIL Image."""
    contents = await file.read()
    try:
        return Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Invalid image file")


# ═══════════════════════════════════════════════════
#  Routes
# ═══════════════════════════════════════════════════

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the frontend SPA."""
    index_file = frontend_path / "index.html"
    if index_file.exists():
        return HTMLResponse(content=index_file.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>Frontend not found</h1><p>Place files in /frontend/</p>")


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "device": str(_device),
        "models_loaded": list(_models.keys()),
    }


@app.get("/api/models")
async def list_models():
    """List available models and their weight status."""
    models = []
    for name in MODEL_OPTIONS:
        cls = MODEL_OPTIONS[name]
        m = cls(num_classes=NUM_CLASSES, pretrained=False)
        tag = m.get_name()
        weight_file = MODEL_DIR / f"{tag}_best.pth"
        n_params = sum(p.numel() for p in m.parameters()) / 1e6

        models.append({
            "name": name,
            "tag": tag,
            "params_M": round(n_params, 1),
            "weights_available": weight_file.exists(),
            "loaded": name in _models,
        })
    return {"models": models}


@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    model_name: str = Form(default="ResNet50"),
):
    """
    Upload a CT image and get classification prediction.

    Returns predicted class, confidence, and per-class probabilities.
    """
    if model_name not in MODEL_OPTIONS:
        raise HTTPException(400, f"Unknown model: {model_name}. Choose from: {list(MODEL_OPTIONS)}")

    pil = await _read_upload(file)
    model = _load_model(model_name)

    tensor = transform(pil).unsqueeze(0).to(_device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, 1)[0]

    pred_idx = probs.argmax().item()
    pred_name = CLASS_NAMES[pred_idx]
    pred_conf = probs[pred_idx].item()

    return {
        "prediction": pred_name,
        "confidence": round(pred_conf, 4),
        "class_index": pred_idx,
        "probabilities": {
            CLASS_NAMES[i]: round(probs[i].item(), 4)
            for i in range(NUM_CLASSES)
        },
        "model": model_name,
    }


@app.post("/api/explain/gradcam")
async def explain_gradcam(
    file: UploadFile = File(...),
    model_name: str = Form(default="ResNet50"),
    target_class: Optional[int] = Form(default=None),
):
    """
    Upload a CT image and get Grad-CAM heatmap overlay.

    Returns base64-encoded heatmap overlay image.
    """
    if model_name not in MODEL_OPTIONS:
        raise HTTPException(400, f"Unknown model: {model_name}")

    pil = await _read_upload(file)
    model = _load_model(model_name)

    tensor = transform(pil).unsqueeze(0).to(_device).requires_grad_(True)

    # Get prediction
    with torch.no_grad():
        logits = model(tensor.detach())
        probs = torch.softmax(logits, 1)[0]
    pred_idx = probs.argmax().item()

    cls = target_class if target_class is not None else pred_idx

    # Generate Grad-CAM
    cam = GradCAM(model)
    tensor_cam = transform(pil).unsqueeze(0).to(_device).requires_grad_(True)
    heatmap = cam.generate(tensor_cam, cls)

    img_np = np.array(pil.resize((IMG_SIZE, IMG_SIZE)))
    overlay = cam.overlay(img_np, heatmap)

    return {
        "heatmap_base64": _image_to_base64(overlay),
        "target_class": CLASS_NAMES[cls],
        "prediction": CLASS_NAMES[pred_idx],
        "confidence": round(probs[pred_idx].item(), 4),
    }


@app.post("/api/explain/lime")
async def explain_lime(
    file: UploadFile = File(...),
    model_name: str = Form(default="ResNet50"),
    target_class: Optional[int] = Form(default=None),
):
    """
    Upload a CT image and get LIME explanation overlay.

    Returns base64-encoded LIME overlay image.
    """
    if model_name not in MODEL_OPTIONS:
        raise HTTPException(400, f"Unknown model: {model_name}")

    pil = await _read_upload(file)
    model = _load_model(model_name)

    # Generate LIME explanation
    lime_exp = LIMEExplainer(model, device=_device)
    explanation = lime_exp.generate(pil)
    overlay = lime_exp.overlay(pil, explanation, target_class=target_class)

    # Get prediction
    tensor = transform(pil).unsqueeze(0).to(_device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, 1)[0]
    pred_idx = probs.argmax().item()

    cls = target_class if target_class is not None else pred_idx

    return {
        "lime_base64": _image_to_base64(overlay),
        "target_class": CLASS_NAMES[cls],
        "prediction": CLASS_NAMES[pred_idx],
        "confidence": round(probs[pred_idx].item(), 4),
    }


@app.get("/api/metrics")
async def get_metrics():
    """Get latest training metrics from results directory."""
    csv_file = RESULTS_DIR / "comparison.csv"
    if not csv_file.exists():
        return {"metrics": [], "message": "No training results yet. Run training first."}

    import pandas as pd
    df = pd.read_csv(csv_file)
    return {"metrics": df.to_dict(orient="records")}


@app.get("/api/mlflow/experiments")
async def get_mlflow_experiments():
    """List MLflow experiment runs."""
    try:
        import mlflow
        from lung_cancer_detection.config import MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        experiment = mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT)

        if experiment is None:
            return {"runs": [], "message": "No experiments found. Run training first."}

        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["start_time DESC"],
            max_results=50,
        )

        if runs.empty:
            return {"runs": [], "message": "No runs found."}

        # Convert to JSON-safe format
        records = []
        for _, row in runs.iterrows():
            record = {
                "run_id": row.get("run_id", ""),
                "run_name": row.get("tags.mlflow.runName", ""),
                "status": row.get("status", ""),
                "start_time": str(row.get("start_time", "")),
            }
            # Add metrics
            for col in runs.columns:
                if col.startswith("metrics."):
                    key = col.replace("metrics.", "")
                    val = row[col]
                    if not (isinstance(val, float) and np.isnan(val)):
                        record[key] = round(float(val), 4) if isinstance(val, (int, float)) else val
            # Add params
            for col in runs.columns:
                if col.startswith("params."):
                    key = col.replace("params.", "")
                    record[f"param_{key}"] = row[col]

            records.append(record)

        return {"runs": records}

    except Exception as e:
        return {"runs": [], "message": f"MLflow error: {str(e)}"}
