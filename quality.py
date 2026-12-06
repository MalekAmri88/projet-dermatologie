"""Contrôle de qualité de l'image : flou et forte compression JPEG.

M2 a mesuré que le modèle perd en fiabilité sur les images floues, bruitées ou très compressées
(JPEG de qualité 10 : 59 mélanomes détectés sur 170 contre 127 en conditions normales, sans seuil).
L'API avertit donc l'utilisateur, sans jamais bloquer l'analyse.

- Flou : variance du Laplacien de l'image en niveaux de gris (faible = peu de détails nets).
- Compression : qualité JPEG estimée à partir de la table de quantification du fichier (JPEG seulement).
"""
import io

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

# Valeurs par défaut PROVISOIRES. Les calibrer avec tools/calibrate_quality.py, puis les copier
# dans model_config.json (clés "blur_threshold" et "jpeg_quality_min").
BLUR_THRESHOLD = 15.0
JPEG_QUALITY_MIN = 40

# Table de quantification de luminance standard (libjpeg, qualité 50)
_STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99], dtype=float)


def estimate_jpeg_quality(img) -> int | None:
    """Qualité JPEG (1-100) estimée depuis la table de quantification ; None si ce n'est pas un JPEG."""
    tables = getattr(img, "quantization", None)
    if getattr(img, "format", None) != "JPEG" or not tables:
        return None
    t = np.asarray(tables.get(0, next(iter(tables.values()))), dtype=float)
    best_q, best_d = None, float("inf")
    for q in range(1, 101):
        scale = 5000 / q if q < 50 else 200 - 2 * q
        ref = np.clip(np.floor((_STD_LUMA * scale + 50) / 100), 1, 255)
        d = abs(ref.mean() - t.mean())
        if d < best_d:
            best_q, best_d = q, d
    return best_q


def sharpness(img) -> float:
    """Variance du Laplacien (niveaux de gris, côté court ramené à 300 px au plus)."""
    g = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    h, w = g.shape
    s = 300 / min(h, w)
    if s < 1:
        g = cv2.resize(g, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def measure(data: bytes) -> dict | None:
    """{"sharpness": float, "jpeg_quality": int | None}, ou None si l'image est illisible."""
    try:
        img = Image.open(io.BytesIO(data))
        q = estimate_jpeg_quality(img)
        img.load()
        return {"sharpness": sharpness(img), "jpeg_quality": q}
    except (UnidentifiedImageError, OSError):
        return None


def assess(data: bytes, blur_threshold: float = BLUR_THRESHOLD,
           jpeg_quality_min: int = JPEG_QUALITY_MIN) -> list[dict]:
    """Liste d'avertissements [{"code", "message", "value"}], vide si l'image est de bonne qualité."""
    m = measure(data)
    if m is None:
        return []
    out = []
    if m["sharpness"] < blur_threshold:
        out.append({"code": "blur", "value": round(m["sharpness"], 1),
                    "message": "Image floue : la fiabilité du modèle baisse nettement sur les images floues. "
                               "Refaire la photo plus nette si possible."})
    if m["jpeg_quality"] is not None and m["jpeg_quality"] < jpeg_quality_min:
        out.append({"code": "jpeg_compressed", "value": m["jpeg_quality"],
                    "message": f"Image très compressée (qualité JPEG estimée : {m['jpeg_quality']}) : "
                               "la fiabilité du modèle baisse sur les images très compressées. "
                               "Utiliser l'image d'origine si possible."})
    return out