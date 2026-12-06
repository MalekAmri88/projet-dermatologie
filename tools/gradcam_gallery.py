"""Mesure le temps d'inférence (prédiction + Grad-CAM) sur CPU. Objectif : <= 3 s.

Usage : python tools/bench_inference.py --images dossier [--n 50]
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    import main as api
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True); ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    files = sorted(Path(a.images).glob("*.jpg"))[: a.n] + sorted(Path(a.images).glob("*.png"))[: a.n]
    files = files[: a.n]
    api.analyze(files[0].read_bytes())  # échauffement
    t = []
    for f in files:
        s = time.perf_counter(); api.analyze(f.read_bytes()); t.append(time.perf_counter() - s)
    t.sort()
    print(f"modèle : {'réel' if api.CLF else 'factice'} | n={len(t)} | moyenne {statistics.mean(t):.2f}s | "
          f"médiane {statistics.median(t):.2f}s | p95 {t[int(0.95 * (len(t) - 1))]:.2f}s | max {t[-1]:.2f}s | "
          f"objectif <= 3 s : {'OK' if t[-1] <= 3 else 'A OPTIMISER'}")


if __name__ == "__main__":
    main()