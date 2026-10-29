import base64
import io
import os
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile, Query
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

from model_architecture import build_model

def resolve_model_path():
    repo_id = os.getenv("HF_MODEL_REPO_ID", "").strip()
    token = os.getenv("HF_TOKEN", "").strip()

    if repo_id:
        if not token:
            raise RuntimeError(
                "HF_TOKEN is required to download the private model."
            )

        from huggingface_hub import hf_hub_download

        return hf_hub_download(
            repo_id=repo_id,
            filename="best_model.pth",
            repo_type="model",
            token=token,
        )

    return os.getenv(
        "MODEL_PATH",
        os.path.join(os.path.dirname(__file__), "models", "best_model.pth"),
    )
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
DEVICE = torch.device("cuda" if torch.cuda.is_available() and os.getenv("USE_CUDA", "0") == "1" else "cpu")

CLASS_INFO = {
    "akiec": {
        "name": "Actinic keratoses / intraepithelial carcinoma",
        "description": "A category that can include precancerous or in-situ keratinocyte lesions.",
        "next_steps": "Arrange professional assessment to determine whether monitoring, treatment or further testing is appropriate."
    },
    "bcc": {
        "name": "Basal cell carcinoma",
        "description": "A common form of skin cancer; image classification alone cannot confirm it.",
        "next_steps": "Arrange prompt assessment by a qualified dermatologist, particularly for a growing, bleeding, crusting or non-healing lesion."
    },
    "bkl": {
        "name": "Benign keratosis-like lesion",
        "description": "A broad group of lesions that are often benign, but the model cannot establish that an individual lesion is harmless.",
        "next_steps": "Seek professional assessment for a new, changing, bleeding, painful, itchy or otherwise concerning lesion."
    },
    "df": {
        "name": "Dermatofibroma",
        "description": "A dermatofibroma is typically a benign, firm skin nodule.",
        "next_steps": "Ask a clinician to assess a new, changing, painful or uncertain lesion."
    },
    "mel": {
        "name": "Melanoma",
        "description": "Melanoma is a potentially serious skin cancer. This model output is not a diagnosis.",
        "next_steps": "Arrange a prompt appointment with a qualified dermatologist. Do not delay care because of a low model score or repeat scans."
    },
    "nv": {
        "name": "Melanocytic nevus (mole)",
        "description": "Many melanocytic nevi are benign, but a model prediction cannot prove that a particular spot is benign.",
        "next_steps": "Have a clinician assess a mole that changes in size, shape or colour, or itches, bleeds or otherwise concerns you."
    },
    "vasc": {
        "name": "Vascular lesion",
        "description": "A broad category of lesions associated with blood vessels; different types have different causes.",
        "next_steps": "Seek professional advice for new, unexplained, changing or concerning lesions."
    },
}
ALIASES = {
    "akiec": "akiec", "ak": "akiec",
    "bcc": "bcc", "bkl": "bkl", "df": "df",
    "mel": "mel", "melanoma": "mel", "nv": "nv", "vasc": "vasc"
}
DISCLAIMER = (
    "Educational research prototype only; not a medical diagnosis or a substitute for a qualified clinician. "
    "A low score or benign-category prediction does not rule out skin cancer."
)

def friendly_code(label: str) -> str:
    value = str(label).strip().lower()
    return ALIASES.get(value, value)

def load_checkpoint(path: str):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Checkpoint not found at {path}. Place best_model.pth in backend/models/ or set MODEL_PATH."
        )
    # Checkpoints from the notebook contain tensors and basic metadata only.
    try:
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
    except TypeError:
        # Compatibility fallback for older PyTorch versions.
        checkpoint = torch.load(
            path,
            map_location="cpu",
            mmap=True,
        )
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint must contain 'model_state_dict'.")
    class_names = checkpoint.get("class_names")
    num_classes = checkpoint.get("num_classes")
    if not isinstance(class_names, (list, tuple)) or not class_names:
        raise ValueError("Checkpoint is missing a valid class_names list.")
    if not isinstance(num_classes, int) or num_classes != len(class_names):
        raise ValueError("Checkpoint num_classes does not match class_names.")
    model = build_model(num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(DEVICE)
    model.eval()
    model_name = str(checkpoint.get("model_name", "TriHybrid"))
    classes = [str(x) for x in class_names]
    del checkpoint
    return model, classes, model_name

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    app.state.class_names = []
    app.state.model_name = None
    app.state.load_error = None
    try:
        model_path = resolve_model_path()
        model, classes, model_name = load_checkpoint(model_path)
        app.state.model = model
        app.state.class_names = classes
        app.state.model_name = model_name
        if DEVICE.type == "cpu":
            torch.set_num_threads(max(1, int(os.getenv("TORCH_NUM_THREADS", "2"))))
    except Exception as exc:
        app.state.load_error = str(exc)
        # Let the API start so /health can explain the issue; /predict returns 503.
        print(f"MODEL_LOAD_FAILED: {type(exc).__name__}: {exc}")
    yield
    app.state.model = None

app = FastAPI(
    title="DermaScan AI API",
    version="1.0.0",
    description="Educational skin-lesion image classification API. Not for clinical diagnosis.",
    lifespan=lifespan,
)

origins = [x.strip() for x in os.getenv("FRONTEND_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000,http://localhost:8080,http://127.0.0.1:8080").split(",") if x.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

def make_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

@app.get("/")
def root():
    return {"service": "DermaScan AI API", "docs": "/docs", "health": "/health"}

@app.get("/health")
def health():
    ready = app.state.model is not None
    result = {
        "status": "ok" if ready else "model_not_ready",
        "model_loaded": ready,
        "device": str(DEVICE),
    }
    if app.state.model_name:
        result["model_name"] = app.state.model_name
    if app.state.load_error:
        result["error"] = app.state.load_error
    return result

@app.get("/classes")
def classes():
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return {
        "classes": [
            {
                "code": label,
                "name": CLASS_INFO.get(friendly_code(label), {}).get("name", label),
            }
            for label in app.state.class_names
        ]
    }

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    include_heatmap: bool = Query(False, description="Optionally return a Grad-CAM PNG as base64."),
):
    model = app.state.model
    class_names = app.state.class_names
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded. Check /health and server logs.")

    allowed_types = {"image/jpeg", "image/png"}
    if file.content_type not in allowed_types:
        raise HTTPException(status_code=415, detail="Upload a JPG/JPEG or PNG image.")
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.close()
    if not raw:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Image exceeds the {MAX_UPLOAD_MB} MB upload limit.")

    try:
        with Image.open(io.BytesIO(raw)) as opened:
            if opened.format not in {"JPEG", "PNG"}:
                raise HTTPException(status_code=415, detail="Only JPG/JPEG and PNG images are supported.")
            image = ImageOps.exif_transpose(opened).convert("RGB")
            image.load()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="The file is not a valid supported image.")

    tensor = make_transform()(image).unsqueeze(0).to(DEVICE)
    try:
        with torch.inference_mode():
            logits = model(tensor)
            probabilities = torch.softmax(logits.float(), dim=1)[0].detach().cpu().numpy()
    except Exception:
        raise HTTPException(status_code=500, detail="Inference failed. Please try another image.")

    if len(probabilities) != len(class_names) or not np.isfinite(probabilities).all():
        raise HTTPException(status_code=500, detail="Model returned an invalid output.")
    predicted_idx = int(np.argmax(probabilities))
    predicted_code = class_names[predicted_idx]
    normalized_code = friendly_code(predicted_code)
    info = CLASS_INFO.get(normalized_code, {
        "name": predicted_code,
        "description": "No class-specific educational information is configured for this label.",
        "next_steps": "Discuss any new, changing or concerning lesion with a qualified clinician."
    })
    class_scores = {
        str(class_names[i]): round(float(probabilities[i]), 6)
        for i in range(len(class_names))
    }

    heatmap_b64: Optional[str] = None
    heatmap_error = None
    if include_heatmap:
        try:
            from pytorch_grad_cam import GradCAM
            from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
            from pytorch_grad_cam.utils.image import show_cam_on_image
            target_layer = model.cnn_branch.stages[-1].blocks[-1]
            cam = GradCAM(model=model, target_layers=[target_layer])
            try:
                grayscale_cam = cam(input_tensor=tensor, targets=[ClassifierOutputTarget(predicted_idx)])[0]
            finally:
                cam.activations_and_grads.release()
                del cam
            resized = image.resize((224, 224))
            rgb = np.asarray(resized).astype(np.float32) / 255.0
            overlay = show_cam_on_image(rgb, grayscale_cam, use_rgb=True)
            buffer = io.BytesIO()
            Image.fromarray(overlay).save(buffer, format="PNG")
            heatmap_b64 = base64.b64encode(buffer.getvalue()).decode("ascii")
        except Exception as exc:
            # Keep the valid classification result even if optional explainability fails.
            heatmap_error = type(exc).__name__

    return {
        "predicted_class": predicted_code,
        "class_name": info["name"],
        "model_score": round(float(probabilities[predicted_idx]), 6),
        "class_scores": class_scores,
        "description": info["description"],
        "next_steps": info["next_steps"],
        "heatmap_png_base64": heatmap_b64,
        "heatmap_error": heatmap_error,
        "disclaimer": DISCLAIMER,
        "score_note": "Scores are model outputs and are not calibrated probabilities of disease or measures of clinical certainty.",
    }
