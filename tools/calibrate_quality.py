"""Calibre les seuils de qualité d'image (flou, JPEG) sur de vraies images HAM10000.

Usage : python tools/calibrate_quality.py --images <dossier de .jpg> [--n 100]

Pour chaque image : netteté normale, netteté après flou gaussien (sigma 3, comme dans le test de robustesse
de M1), et qualité JPEG estimée de l'original puis après recompression en qualité 10.
Le script propose un seuil à copier dans model_config.json.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from quality import measure  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True); ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    files = sorted(Path(a.images).glob("*.jpg"))[: a.n]
    if not files:
        sys.exit("Aucune image .jpg trouvée")
    normal, flou, q_orig, q_fort = [], [], [], []
    for f in files:
        data = f.read_bytes()
        m = measure(data)
        normal.append(m["sharpness"])
        if m["jpeg_quality"] is not None:
            q_orig.append(m["jpeg_quality"])
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        ok, png = cv2.imencode(".png", cv2.GaussianBlur(img, (0, 0), sigmaX=3))
        flou.append(measure(png.tobytes())["sharpness"])
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 10])
        q_fort.append(measure(jpg.tobytes())["jpeg_quality"])
    p = lambda x, k: float(np.percentile(x, k))
    print(f"{len(files)} images")
    print(f"Netteté normale   : 5e centile {p(normal, 5):.1f} | médiane {p(normal, 50):.1f}")
    print(f"Netteté après flou: médiane {p(flou, 50):.1f} | 95e centile {p(flou, 95):.1f}")
    if p(normal, 5) > p(flou, 95):
        seuil = float(np.sqrt(p(normal, 5) * p(flou, 95)))
        print("Les distributions sont séparées.")
    else:
        seuil = float((p(normal, 5) + p(flou, 95)) / 2)
        print("ATTENTION : les distributions se recouvrent, le seuil sera imparfait.")
    faux = np.mean(np.array(normal) < seuil) * 100
    vrai = np.mean(np.array(flou) < seuil) * 100
    print(f"Seuil proposé : {seuil:.1f}  ->  images nettes signalées à tort : {faux:.0f} % | floues détectées : {vrai:.0f} %")
    if q_orig:
        print(f"Qualité JPEG estimée des originaux : min {min(q_orig)}, médiane {int(np.median(q_orig))}")
    print(f"Qualité JPEG estimée après recompression q=10 : médiane {int(np.median(q_fort))}")
    print("\nA copier dans model_config.json :")
    print(f'  "blur_threshold": {seuil:.1f},')
    print('  "jpeg_quality_min": 40')


if __name__ == "__main__":
    main()