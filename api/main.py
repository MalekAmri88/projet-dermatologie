"""API M3 - Projet dermatologie.

Le format JSON de /predict est décrit dans README.md.
L'ordre des classes vient UNIQUEMENT de classes.json.
"""
import base64
import io
import json
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from PIL import Image, UnidentifiedImageError

from quality import assess

BASE = Path(__file__).parent
UNCERTAINTY_THRESHOLD = 0.6  # proba max < 0,6 => incertain
ALLOWED_FORMATS = {"JPEG", "PNG", "TIFF"}
MAX_BYTES = 15 * 1024 * 1024

_cfg = json.loads((BASE / "classes.json").read_text(encoding="utf-8"))
# Ordre officiel = label_index de classes.json (akiec=0 ... vasc=6)
CLASSES = [
    {"id": _cfg["label_index"][code], "code": code, "label": _cfg["noms"][code], "risk": _cfg["risque"][code]}
    for code in sorted(_cfg["codes"], key=lambda c: _cfg["label_index"][c])
]
assert [c["id"] for c in CLASSES] == list(range(7)), "classes.json invalide"

# --- Modèle réel (si model_config.json + poids présents), sinon mode factice ---
CLF = None
MEL_THRESHOLD = None  # seuil de la classe mel (fichier de config de M2)
QUALITY_CFG = {}      # seuils d'avertissement qualité (flou, JPEG), voir quality.py
_cfg_path = BASE / "model_config.json"
if _cfg_path.exists():
    _mcfg = json.loads(_cfg_path.read_text(encoding="utf-8"))
    QUALITY_CFG = {k: _mcfg[k] for k in ("blur_threshold", "jpeg_quality_min") if k in _mcfg}
    if (BASE / _mcfg["weights"]).exists():
        from model_loader import Classifier
        CLF = Classifier(_mcfg, [c["code"] for c in CLASSES])
        UNCERTAINTY_THRESHOLD = _mcfg.get("uncertainty_threshold", UNCERTAINTY_THRESHOLD)
        MEL_THRESHOLD = _mcfg.get("mel_threshold")

app = FastAPI(title="API Dermatologie - M3", version="1.0.0")


def load_image(data: bytes) -> Image.Image:
    """Vérifie le format (JPG/PNG/TIFF) et supprime les métadonnées EXIF."""
    try:
        img = Image.open(io.BytesIO(data))
        fmt = img.format
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(415, "Fichier illisible ou format non supporté (JPG, PNG, TIFF).")
    if fmt not in ALLOWED_FORMATS:
        raise HTTPException(415, f"Format {fmt} refusé. Formats acceptés : JPG, PNG, TIFF.")
    img = img.convert("RGB")
    # Recopie des pixels dans une image neuve : aucune métadonnée (EXIF) n'est conservée.
    return Image.fromarray(np.asarray(img))


def predict_dummy(img: Image.Image) -> list[float]:
    """Réponse factice, déterministe selon l'image. Utilisée tant qu'il n'y a pas de modèle."""
    seed = int(np.asarray(img.resize((8, 8))).sum()) % (2**32)
    p = np.random.default_rng(seed).dirichlet(np.ones(len(CLASSES)) * 0.5)
    return p.tolist()


def dummy_heatmap(img: Image.Image) -> str:
    """Heatmap factice (PNG base64)."""
    buf = io.BytesIO()
    Image.new("RGB", img.size, (255, 0, 0)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


MEL = next(c["id"] for c in CLASSES if c["code"] == "mel")


def decide(probs: list[float], mel_threshold: float | None) -> tuple[int, bool]:
    """Classe finale. Règle de M2 : on répond « mélanome » dès que sa probabilité atteint le seuil
    (choisi sur la validation pour viser un recall élevé), sinon on prend la plus grande probabilité."""
    if mel_threshold is not None and probs[MEL] >= mel_threshold:
        return MEL, True
    return max(range(len(probs)), key=probs.__getitem__), False


def build_response(probs: list[float], heatmap_b64: str, elapsed_ms: int, k: int | None = None,
                   mel_triggered: bool = False, quality_warnings: list[dict] | None = None) -> dict:
    if k is None:
        k = max(range(len(probs)), key=probs.__getitem__)
    c = CLASSES[k]
    return {
        "class_id": c["id"],
        "class_code": c["code"],
        "label": c["label"],
        "risk": c["risk"],
        "confidence": round(probs[k], 4),
        "probabilities": {cl["code"]: round(p, 4) for cl, p in zip(CLASSES, probs)},
        "uncertain": probs[k] < UNCERTAINTY_THRESHOLD,
        "mel_threshold_triggered": mel_triggered,
        "quality_warnings": quality_warnings or [],
        "heatmap": heatmap_b64,
        "inference_time_ms": elapsed_ms,
    }


@app.get("/health")
def health():
    return {"status": "ok", "model": "real" if CLF else "dummy"}


def analyze(data: bytes) -> tuple[Image.Image, dict]:
    """Pipeline complet : image brute -> (image nettoyée, réponse JSON)."""
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Fichier trop volumineux (max 15 Mo).")
    t0 = time.perf_counter()
    img = load_image(data)
    warnings = assess(data, **QUALITY_CFG)  # flou, JPEG très compressé : avertit sans bloquer
    if CLF is None:
        probs, heat = predict_dummy(img), dummy_heatmap(img)
        k, triggered = decide(probs, None)
    else:
        from gradcam import cam_map, overlay_b64
        x = CLF.preprocess(img)
        probs = CLF.probs(x)
        k, triggered = decide(probs, MEL_THRESHOLD)
        cam = cam_map(CLF, x, CLF.reorder[k])  # Grad-CAM de la classe FINALE (indice du modèle)
        heat = overlay_b64(img, cam, CLF.size)
    return img, build_response(probs, heat, int((time.perf_counter() - t0) * 1000), k, triggered, warnings)


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    _, result = analyze(await file.read())
    return result


@app.post("/report")
async def report(file: UploadFile = File(...)):
    """Renvoie le rapport PDF (image, prédiction, risque, probabilités, heatmap, date, avertissement)."""
    from report import build_pdf
    img, result = analyze(await file.read())
    pdf = build_pdf(img, result, CLASSES)
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": 'attachment; filename="rapport_dermatologie.pdf"'})