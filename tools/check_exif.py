"""Vérifie sur N images que l'EXIF est bien supprimé et que le temps d'analyse reste <= 3 s.

Usage : python tools/check_exif.py --images <dossier> [--n 50]
"""
import argparse
import io
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    import main as api
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True); ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    files = (sorted(Path(a.images).glob("*.jpg")) + sorted(Path(a.images).glob("*.png")))[: a.n]
    avec_exif = exif_restant = lents = 0
    tmax = 0.0
    for f in files:
        data = f.read_bytes()
        if len(Image.open(io.BytesIO(data)).getexif()) > 0:
            avec_exif += 1
        t = time.perf_counter()
        img, _ = api.analyze(data)
        dt = time.perf_counter() - t
        tmax = max(tmax, dt); lents += dt > 3
        buf = io.BytesIO(); img.save(buf, format="PNG")      # ce qui serait renvoyé / stocké
        if len(img.getexif()) > 0 or len(Image.open(io.BytesIO(buf.getvalue())).getexif()) > 0:
            exif_restant += 1
    print(f"{len(files)} images | avec EXIF au départ : {avec_exif} | EXIF restant après nettoyage : {exif_restant} "
          f"| temps max {tmax:.2f}s | > 3 s : {lents}")
    print("OK" if exif_restant == 0 and lents == 0 else "A CORRIGER")


if __name__ == "__main__":
    main()