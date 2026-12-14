"""quality.py TEMPORAIRE (M4) : à remplacer par le quality.py de M3 dès qu'il est disponible.

main.py appelle assess(data, blur_threshold=..., jpeg_quality_min=...) et attend une liste d'avertissements
{"code", "message", "value"}. Cette version ne détecte que le flou (variance du Laplacien).
"""
import io

import numpy as np
from PIL import Image


def assess(data: bytes, blur_threshold: float = 15.0, jpeg_quality_min: int = 40) -> list[dict]:
    warnings = []
    try:
        import cv2
        gris = cv2.cvtColor(np.asarray(Image.open(io.BytesIO(data)).convert("RGB")), cv2.COLOR_RGB2GRAY)
        valeur = float(cv2.Laplacian(gris, cv2.CV_64F).var())
        if valeur < blur_threshold:
            warnings.append({"code": "blur", "message": "Image floue : la fiabilité du résultat est réduite.",
                             "value": round(valeur, 1)})
    except Exception:
        pass
    return warnings
