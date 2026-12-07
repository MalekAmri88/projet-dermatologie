
"""API M3 - Projet dermatologie : vraie prédiction ConvNeXt-Tiny."""

import base64
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

# Permet d'importer model_loader.py depuis le dossier parent
BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path.insert(0, str(ROOT))

from model_loader import Classifier
from gradcam import cam_map, overlay_b64

MAX_BYTES = 15 * 1024 * 1024
ALLOWED_FORMATS = {"JPEG", "PNG", "TIFF"}

# Charger les classes officielles
_cfg = json.loads((BASE / "classes.json").read_text(encoding="utf-8"))

CLASSES = [
    {
        "id": _cfg["label_index"][code],
        "code": code,
        "label": _cfg["noms"][code],
        "risk": _cfg["risque"][code],
    }
    for code in sorted(_cfg["codes"], key=lambda c: _cfg["label_index"][c])
]

assert [c["id"] for c in CLASSES] == list(range(7))

# Charger la configuration et le vrai modèle
model_cfg = json.loads((ROOT / "model_config.json").read_text(encoding="utf-8"))
classifier = Classifier(
    model_cfg,
    [c["code"] for c in CLASSES]
)

MEL_THRESHOLD = model_cfg.get("mel_threshold", 0.1)
UNCERTAINTY_THRESHOLD = model_cfg.get("uncertainty_threshold", 0.6)
MEL_INDEX = next(i for i, c in enumerate(CLASSES) if c["code"] == "mel")

app = FastAPI(title="API Dermatologie - M3", version="0.2.0")


def load_image(data: bytes) -> Image.Image:
    """Valide l'image et supprime ses métadonnées EXIF."""
    try:
        img = Image.open(io.BytesIO(data))
        fmt = img.format
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            415,
            "Fichier illisible ou format non supporté (JPG, PNG, TIFF)."
        )

    if fmt not in ALLOWED_FORMATS:
        raise HTTPException(
            415,
            f"Format {fmt} refusé. Formats acceptés : JPG, PNG, TIFF."
        )

    img = img.convert("RGB")
    return Image.fromarray(np.asarray(img))


def predict_real(img: Image.Image) -> list[float]:
    """Prétraitement et prédiction avec le vrai modèle ConvNeXt-Tiny."""
    x = classifier.preprocess(img)
    return classifier.probs(x)



def build_response(
    probs: list[float],
    heatmap_b64: str,
    elapsed_ms: int
) -> dict:

    # Règle de décision MEL définie dans model_config.json
    if probs[MEL_INDEX] >= MEL_THRESHOLD:
        k = MEL_INDEX
    else:
        k = int(np.argmax(probs))

    c = CLASSES[k]

    return {
        "class_id": c["id"],
        "class_code": c["code"],
        "label": c["label"],
        "risk": c["risk"],
        "confidence": round(probs[k], 4),
        "probabilities": {
            cl["code"]: round(float(p), 4)
            for cl, p in zip(CLASSES, probs)
        },
        "uncertain": probs[k] < UNCERTAINTY_THRESHOLD,
        "heatmap": heatmap_b64,
        "inference_time_ms": elapsed_ms,
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": "convnext_tiny.fb_in22k_ft_in1k"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()

    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Fichier trop volumineux (max 15 Mo).")

    t0 = time.perf_counter()

    img = load_image(data)

    # Prétraitement et prédiction avec le vrai modèle
    x = classifier.preprocess(img)
    probs = classifier.probs(x)

    # Appliquer la règle de décision MEL
    if probs[MEL_INDEX] >= MEL_THRESHOLD:
        predicted_index = MEL_INDEX
    else:
        predicted_index = int(np.argmax(probs))

    # Générer la vraie Grad-CAM
    cam = cam_map(classifier, x, predicted_index)

    heat = overlay_b64(img, cam, int(model_cfg["input_size"]))

    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    return build_response(probs, heat, elapsed_ms)
